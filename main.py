import argparse
import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from audio_to_text import require_openai_key, transcribe_audio
from cache_manager import (
    get_cached_answer,
    get_cached_transcription,
    set_cached_answer,
    set_cached_transcription,
)
from recording import record_microphone_until_interrupt
from text_storage import list_saved_text_files, read_text_file, resolve_text_file, save_transcript_text

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


def _normalize_environment_keys() -> None:
    if "OPENAI_API_KEY" not in os.environ and "openai_api_key" in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["openai_api_key"]
    os.environ.pop("openai_api_key", None)
    os.environ.pop("google_api_key", None)


_normalize_environment_keys()

_original_cwd = Path.cwd()
try:
    os.chdir(BASE_DIR.parent)
    from chromadb.config import Settings as ChromaSettings
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
finally:
    os.chdir(_original_cwd)

FALLBACK_MESSAGE = "I don't know, please ask based on the text information only."
VECTOR_DB_DIR = BASE_DIR / "db"
RECORDINGS_DIR = BASE_DIR / "recordings"


def build_chroma_settings(persist_directory: Path) -> ChromaSettings:
    # Guard against unexpected lowercase env vars injected by shell/profile.
    os.environ.pop("openai_api_key", None)
    os.environ.pop("google_api_key", None)
    return ChromaSettings(
        is_persistent=True,
        persist_directory=str(persist_directory),
        _env_file=None,
    )


def compute_session_signature(session_name: str) -> str:
    session_db_dir = VECTOR_DB_DIR / session_name
    if not session_db_dir.exists():
        return "missing"

    digest = hashlib.sha256()
    for path in sorted(session_db_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(session_db_dir).as_posix()
            stat = path.stat()
            digest.update(f"{rel}|{stat.st_size}|{int(stat.st_mtime_ns)}".encode("utf-8"))
    return digest.hexdigest()


def create_chunks(transcript_text: str, source_path: Path, session_name: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(transcript_text)
    return [
        Document(
            page_content=chunk,
            metadata={
                "source": str(source_path),
                "session_name": session_name,
                "chunk_index": idx,
            },
        )
        for idx, chunk in enumerate(raw_chunks)
    ]


def build_vector_store(session_name: str, chunks: list[Document], embedding_model: str) -> Path:
    require_openai_key()

    session_db_dir = VECTOR_DB_DIR / session_name
    if session_db_dir.exists():
        shutil.rmtree(session_db_dir)

    session_db_dir.mkdir(parents=True, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=embedding_model)
    chroma_settings = build_chroma_settings(session_db_dir)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(session_db_dir),
        client_settings=chroma_settings,
        collection_name="class_transcript",
        collection_metadata={"hnsw:space": "cosine"},
    )

    return session_db_dir


def load_vector_store(session_name: str, embedding_model: str) -> Chroma:
    require_openai_key()

    session_db_dir = VECTOR_DB_DIR / session_name
    if not session_db_dir.exists():
        raise FileNotFoundError(
            f"No vector DB found for session '{session_name}'. Run ingest-audio first."
        )

    embeddings = OpenAIEmbeddings(model=embedding_model)
    chroma_settings = build_chroma_settings(session_db_dir)
    return Chroma(
        persist_directory=str(session_db_dir),
        client_settings=chroma_settings,
        embedding_function=embeddings,
        collection_name="class_transcript",
        collection_metadata={"hnsw:space": "cosine"},
    )


def answer_question(
    db: Chroma,
    session_name: str,
    session_signature: str,
    question: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
) -> tuple[str, bool]:
    require_openai_key()
    normalized_question = question.strip().lower()
    summary_intent_terms = [
        "summary",
        "summarize",
        "main topic",
        "topics discussed",
        "what was discussed",
        "key points",
        "overview",
    ]
    is_summary_request = any(term in normalized_question for term in summary_intent_terms)

    cached_answer = get_cached_answer(
        session_name=session_name,
        session_signature=session_signature,
        question=question,
        llm_model=llm_model,
        top_k=top_k,
        score_threshold=score_threshold,
    )
    if cached_answer is not None:
        # If we previously cached fallback for summary-style query, recompute with broader context.
        if not (is_summary_request and cached_answer == FALLBACK_MESSAGE):
            return cached_answer, True

    model = ChatOpenAI(model=llm_model, temperature=0)

    if is_summary_request:
        summary_docs = db.similarity_search(question, k=max(top_k, 12))
        if not summary_docs:
            answer = FALLBACK_MESSAGE
            set_cached_answer(
                session_name=session_name,
                session_signature=session_signature,
                question=question,
                llm_model=llm_model,
                top_k=top_k,
                score_threshold=score_threshold,
                answer=answer,
            )
            return answer, False

        summary_context = "\n\n".join(
            [f"[Chunk {doc.metadata.get('chunk_index', 'NA')}] {doc.page_content}" for doc in summary_docs]
        )
        summary_prompt = (
            "You must answer ONLY using the transcript context below. "
            "Provide a clear class summary and main topics discussed. "
            f"If the context is not about the asked question, reply exactly with: {FALLBACK_MESSAGE}\n\n"
            f"Question: {question}\n\n"
            f"Transcript Context:\n{summary_context}"
        )
        summary_response = model.invoke(
            [
                SystemMessage(content="You are a strict transcript-based assistant."),
                HumanMessage(content=summary_prompt),
            ]
        )
        summary_answer = summary_response.content.strip() or FALLBACK_MESSAGE
        set_cached_answer(
            session_name=session_name,
            session_signature=session_signature,
            question=question,
            llm_model=llm_model,
            top_k=top_k,
            score_threshold=score_threshold,
            answer=summary_answer,
        )
        return summary_answer, False

    scored_docs = db.similarity_search_with_relevance_scores(question, k=top_k)
    filtered_docs = [doc for doc, score in scored_docs if score is not None and score >= score_threshold]
    non_null_scores = [score for _, score in scored_docs if score is not None]

    if not filtered_docs and scored_docs and non_null_scores and max(non_null_scores) >= 0.05:
        # Some Chroma setups return low-but-useful relevance values; allow top matches.
        filtered_docs = [doc for doc, _ in scored_docs[: min(3, len(scored_docs))]]

    if not filtered_docs:
        answer = FALLBACK_MESSAGE
        set_cached_answer(
            session_name=session_name,
            session_signature=session_signature,
            question=question,
            llm_model=llm_model,
            top_k=top_k,
            score_threshold=score_threshold,
            answer=answer,
        )
        return answer, False

    context = "\n\n".join(
        [f"[Chunk {doc.metadata.get('chunk_index', 'NA')}] {doc.page_content}" for doc in filtered_docs]
    )

    prompt = (
        "You must answer ONLY using the transcript context provided below. "
        "If the question is unrelated to the context OR the answer is missing in the context, "
        f"reply exactly with: {FALLBACK_MESSAGE}\n\n"
        f"Question: {question}\n\n"
        f"Transcript Context:\n{context}"
    )

    response = model.invoke(
        [
            SystemMessage(content="You are a strict transcript-based assistant."),
            HumanMessage(content=prompt),
        ]
    )

    answer = response.content.strip()
    if not answer:
        answer = FALLBACK_MESSAGE

    set_cached_answer(
        session_name=session_name,
        session_signature=session_signature,
        question=question,
        llm_model=llm_model,
        top_k=top_k,
        score_threshold=score_threshold,
        answer=answer,
    )
    return answer, False


def ingest_audio_to_session(
    audio_path: Path,
    session_name: str,
    transcription_model: str,
    embedding_model: str,
    chunk_minutes: int,
) -> tuple[str, Path, Path, int]:
    transcript_text = get_cached_transcription(
        audio_path=audio_path,
        transcription_model=transcription_model,
        chunk_minutes=chunk_minutes,
    )
    if transcript_text is not None:
        print(f"Using cached transcription for: {audio_path}")
    else:
        print(f"Transcribing audio: {audio_path}")
        transcript_text = transcribe_audio(
            audio_path,
            transcription_model=transcription_model,
            chunk_minutes=chunk_minutes,
        )
        set_cached_transcription(
            audio_path=audio_path,
            transcription_model=transcription_model,
            chunk_minutes=chunk_minutes,
            transcript_text=transcript_text,
        )
        print("Saved transcription to cache.")

    print("Saving transcript in date-wise text format...")
    transcript_path = save_transcript_text(transcript_text, audio_path, session_name)

    print("Chunking transcript...")
    chunks = create_chunks(transcript_text, transcript_path, session_name)

    print("Building vector store...")
    session_db_dir = build_vector_store(session_name, chunks, embedding_model)

    return transcript_text, transcript_path, session_db_dir, len(chunks)


def generate_detailed_summary(transcript_text: str, llm_model: str) -> str:
    require_openai_key()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    sections = splitter.split_text(transcript_text)

    model = ChatOpenAI(model=llm_model, temperature=0)

    per_section_summaries: list[str] = []
    for idx, section in enumerate(sections, start=1):
        section_prompt = (
            f"Summarize lecture transcript section {idx}/{len(sections)}. "
            "Keep factual details only from this section. "
            "Include main concepts, examples, definitions, and action items.\n\n"
            f"Section text:\n{section}"
        )
        section_result = model.invoke(
            [
                SystemMessage(content="You are a precise academic note-taking assistant."),
                HumanMessage(content=section_prompt),
            ]
        )
        per_section_summaries.append(section_result.content.strip())

    merge_prompt = (
        "Create one detailed but readable class summary from these section summaries. "
        "Use headings: Topics Discussed, Key Concepts, Important Details, and Action Items/Homework. "
        "Use only provided content and do not add external facts.\n\n"
        f"Section summaries:\n\n{'\n\n'.join(per_section_summaries)}"
    )

    final_result = model.invoke(
        [
            SystemMessage(content="You synthesize accurate educational summaries."),
            HumanMessage(content=merge_prompt),
        ]
    )
    return final_result.content.strip()


def start_chat_session(
    session_name: str,
    embedding_model: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
) -> None:
    db = load_vector_store(session_name, embedding_model)
    session_signature = compute_session_signature(session_name)
    print(f"\nYou can now ask questions for session '{session_name}'. Type 'quit', 'exit', or 'done' to close.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit", "done"}:
            print("Goodbye!")
            return

        answer, cache_hit = answer_question(
            db=db,
            session_name=session_name,
            session_signature=session_signature,
            question=question,
            llm_model=llm_model,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        print(f"Assistant: {answer}")
        print(f"(cache: {'hit' if cache_hit else 'miss'})")


def ingest_audio_command(args: argparse.Namespace) -> None:
    audio_path = Path(args.audio_path).expanduser().resolve()
    transcript_text, transcript_path, session_db_dir, chunk_count = ingest_audio_to_session(
        audio_path=audio_path,
        session_name=args.session_name,
        transcription_model=args.transcription_model,
        embedding_model=args.embedding_model,
        chunk_minutes=args.chunk_minutes,
    )

    print("\nIngestion complete")
    print(f"Session name: {args.session_name}")
    print(f"Transcript text file: {transcript_path}")
    print(f"Vector DB: {session_db_dir}")
    print(f"Transcript length: {len(transcript_text)} characters")
    print(f"Chunks indexed: {chunk_count}")


def ask_command(args: argparse.Namespace) -> None:
    db = load_vector_store(args.session_name, args.embedding_model)
    session_signature = compute_session_signature(args.session_name)
    answer, cache_hit = answer_question(
        db=db,
        session_name=args.session_name,
        session_signature=session_signature,
        question=args.question,
        llm_model=args.llm_model,
        top_k=args.top_k,
        score_threshold=args.score_threshold,
    )
    print(f"\nQuestion: {args.question}\n")
    print(f"Answer: {answer}")
    print(f"Cache: {'hit' if cache_hit else 'miss'}")


def chat_command(args: argparse.Namespace) -> None:
    start_chat_session(
        session_name=args.session_name,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        top_k=args.top_k,
        score_threshold=args.score_threshold,
    )


def list_texts_command(_: argparse.Namespace) -> None:
    files = list_saved_text_files()
    if not files:
        print("No saved transcript text files found yet.")
        return

    print("Saved transcript text files:")
    for idx, file_path in enumerate(files, start=1):
        print(f"{idx}. {file_path}")


def show_text_command(args: argparse.Namespace) -> None:
    text_path = resolve_text_file(args.file_path)
    content = read_text_file(text_path)

    print(f"\nShowing full transcript text from: {text_path}\n")
    print(content)


def record_live_command(args: argparse.Namespace) -> None:
    session_name = args.session_name or datetime.now().strftime("live_%Y%m%d_%H%M%S")
    audio_path = RECORDINGS_DIR / f"{session_name}.wav"

    print(f"Session: {session_name}")
    print(f"Audio will be saved to: {audio_path}")

    record_microphone_until_interrupt(
        output_path=audio_path,
        audio_input=args.audio_input,
        sample_rate=args.sample_rate,
        channels=args.channels,
    )

    if not audio_path.exists() or audio_path.stat().st_size < 4096:
        raise RuntimeError("Recording seems empty. Please try again and speak before stopping.")

    transcript_text, transcript_path, session_db_dir, chunk_count = ingest_audio_to_session(
        audio_path=audio_path,
        session_name=session_name,
        transcription_model=args.transcription_model,
        embedding_model=args.embedding_model,
        chunk_minutes=args.chunk_minutes,
    )

    print("\nDetailed class summary:")
    summary = generate_detailed_summary(transcript_text, args.llm_model)
    print(summary)

    print("\nSession is ready for follow-up questions.")
    print(f"Transcript text file: {transcript_path}")
    print(f"Vector DB: {session_db_dir}")
    print(f"Chunks indexed: {chunk_count}")

    start_chat_session(
        session_name=session_name,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        top_k=args.top_k,
        score_threshold=args.score_threshold,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Voice-to-Text RAG: record class audio, transcribe, summarize, and answer questions "
            "from transcript only."
        )
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    record_parser = subparsers.add_parser(
        "record-live",
        help="Start microphone recording now. Press Ctrl+C to stop and continue with summary + Q&A.",
    )
    record_parser.add_argument("--session-name", help="Optional session name. Auto-generated if omitted.")
    record_parser.add_argument("--audio-input", help="Optional ffmpeg audio input device index/name.")
    record_parser.add_argument("--sample-rate", type=int, default=16000, help="Recording sample rate.")
    record_parser.add_argument("--channels", type=int, default=1, help="Number of audio channels.")
    record_parser.add_argument("--transcription-model", default="whisper-1", help="OpenAI transcription model.")
    record_parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")
    record_parser.add_argument("--llm-model", default="gpt-4o-mini", help="OpenAI chat model.")
    record_parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=20,
        help="For long audio, split into this many minutes per chunk before transcription.",
    )
    record_parser.add_argument("--top-k", type=int, default=4, help="Top documents to retrieve in Q&A.")
    record_parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.25,
        help="Minimum relevance score required to answer from context.",
    )
    record_parser.set_defaults(func=record_live_command)

    ingest_parser = subparsers.add_parser("ingest-audio", help="Transcribe an audio file and build session vector DB.")
    ingest_parser.add_argument("--audio-path", required=True, help="Path to classroom audio file.")
    ingest_parser.add_argument("--session-name", required=True, help="Unique session name (example: math_class_day1).")
    ingest_parser.add_argument("--transcription-model", default="whisper-1", help="OpenAI transcription model.")
    ingest_parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")
    ingest_parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=20,
        help="For long audio, split into this many minutes per chunk before transcription.",
    )
    ingest_parser.set_defaults(func=ingest_audio_command)

    ask_parser = subparsers.add_parser("ask", help="Ask one question from an indexed session.")
    ask_parser.add_argument("--session-name", required=True, help="Session name used at ingest time.")
    ask_parser.add_argument("--question", required=True, help="User question.")
    ask_parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")
    ask_parser.add_argument("--llm-model", default="gpt-4o-mini", help="OpenAI chat model.")
    ask_parser.add_argument("--top-k", type=int, default=4, help="Top documents to retrieve.")
    ask_parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.25,
        help="Minimum relevance score required to answer from context.",
    )
    ask_parser.set_defaults(func=ask_command)

    chat_parser = subparsers.add_parser("chat", help="Interactive chat mode for an indexed session.")
    chat_parser.add_argument("--session-name", required=True, help="Session name used at ingest time.")
    chat_parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")
    chat_parser.add_argument("--llm-model", default="gpt-4o-mini", help="OpenAI chat model.")
    chat_parser.add_argument("--top-k", type=int, default=4, help="Top documents to retrieve.")
    chat_parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.25,
        help="Minimum relevance score required to answer from context.",
    )
    chat_parser.set_defaults(func=chat_command)

    list_parser = subparsers.add_parser("list-texts", help="List all saved transcript text files (date-wise).")
    list_parser.set_defaults(func=list_texts_command)

    show_parser = subparsers.add_parser("show-text", help="Show full text content of a saved transcript file.")
    show_parser.add_argument("--file-path", required=True, help="Path to one transcript text file.")
    show_parser.set_defaults(func=show_text_command)

    return parser


def main() -> None:
    # If user runs `python main.py` without any args, start live recording flow.
    if len(sys.argv) == 1:
        default_args = argparse.Namespace(
            session_name=None,
            audio_input=None,
            sample_rate=16000,
            channels=1,
            transcription_model="whisper-1",
            embedding_model="text-embedding-3-small",
            llm_model="gpt-4o-mini",
            chunk_minutes=20,
            top_k=4,
            score_threshold=0.25,
        )
        record_live_command(default_args)
        return

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
