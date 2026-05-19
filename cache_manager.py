import hashlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
TRANSCRIPT_CACHE_DIR = CACHE_DIR / "transcriptions"
ANSWER_CACHE_DIR = CACHE_DIR / "answers"


def _ensure_cache_dirs() -> None:
    TRANSCRIPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ANSWER_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _transcription_cache_key(audio_path: Path, transcription_model: str, chunk_minutes: int) -> str:
    source_hash = _file_sha256(audio_path)
    raw_key = f"{source_hash}|{transcription_model}|{chunk_minutes}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def get_cached_transcription(audio_path: Path, transcription_model: str, chunk_minutes: int) -> str | None:
    _ensure_cache_dirs()
    cache_key = _transcription_cache_key(audio_path, transcription_model, chunk_minutes)
    cache_file = TRANSCRIPT_CACHE_DIR / f"{cache_key}.txt"
    if not cache_file.exists():
        return None
    return cache_file.read_text(encoding="utf-8")


def set_cached_transcription(
    audio_path: Path,
    transcription_model: str,
    chunk_minutes: int,
    transcript_text: str,
) -> Path:
    _ensure_cache_dirs()
    cache_key = _transcription_cache_key(audio_path, transcription_model, chunk_minutes)
    cache_file = TRANSCRIPT_CACHE_DIR / f"{cache_key}.txt"
    cache_file.write_text(transcript_text, encoding="utf-8")
    return cache_file


def _answer_cache_file(session_name: str) -> Path:
    safe_name = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in session_name)
    return ANSWER_CACHE_DIR / f"{safe_name}.json"


def _answer_cache_key(
    session_signature: str,
    question: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
) -> str:
    normalized_question = " ".join(question.strip().lower().split())
    raw_key = f"{session_signature}|{normalized_question}|{llm_model}|{top_k}|{score_threshold}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def get_cached_answer(
    session_name: str,
    session_signature: str,
    question: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
) -> str | None:
    _ensure_cache_dirs()
    cache_file = _answer_cache_file(session_name)
    if not cache_file.exists():
        return None

    data = json.loads(cache_file.read_text(encoding="utf-8"))
    key = _answer_cache_key(session_signature, question, llm_model, top_k, score_threshold)
    return data.get(key)


def set_cached_answer(
    session_name: str,
    session_signature: str,
    question: str,
    llm_model: str,
    top_k: int,
    score_threshold: float,
    answer: str,
) -> Path:
    _ensure_cache_dirs()
    cache_file = _answer_cache_file(session_name)
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        data = {}

    key = _answer_cache_key(session_signature, question, llm_model, top_k, score_threshold)
    data[key] = answer
    cache_file.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")
    return cache_file
