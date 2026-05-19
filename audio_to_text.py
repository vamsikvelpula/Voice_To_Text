import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from openai import OpenAI


def require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")


def _transcribe_single_file(audio_path: Path, transcription_model: str) -> str:
    client = OpenAI()
    with audio_path.open("rb") as audio_file:
        transcript_text = client.audio.transcriptions.create(
            model=transcription_model,
            file=audio_file,
            response_format="text",
        )

    if not transcript_text or not str(transcript_text).strip():
        raise ValueError("Transcription returned empty text.")

    return str(transcript_text).strip()


def _get_audio_duration_seconds(audio_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def transcribe_audio(
    audio_path: Path,
    transcription_model: str = "whisper-1",
    chunk_minutes: int = 20,
) -> str:
    require_openai_key()

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be greater than 0.")

    ffmpeg_exists = shutil.which("ffmpeg") is not None
    ffprobe_exists = shutil.which("ffprobe") is not None
    if not ffmpeg_exists or not ffprobe_exists:
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if file_size_mb > 24:
            raise RuntimeError(
                "Large audio file detected but ffmpeg/ffprobe is not installed. "
                "Install ffmpeg to enable automatic chunking for long audio."
            )
        return _transcribe_single_file(audio_path, transcription_model)

    chunk_seconds = int(chunk_minutes * 60)
    try:
        duration_seconds = _get_audio_duration_seconds(audio_path)
    except (subprocess.CalledProcessError, ValueError):
        return _transcribe_single_file(audio_path, transcription_model)
    if duration_seconds <= chunk_seconds:
        return _transcribe_single_file(audio_path, transcription_model)

    with tempfile.TemporaryDirectory(prefix="voice_chunks_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        output_suffix = audio_path.suffix if audio_path.suffix else ".mp3"
        pattern = tmp_path / f"chunk_%04d{output_suffix}"

        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-f",
                "segment",
                "-segment_time",
                str(chunk_seconds),
                "-reset_timestamps",
                "1",
                "-c",
                "copy",
                str(pattern),
            ],
            check=True,
        )

        chunk_files = sorted(tmp_path.glob(f"chunk_*{output_suffix}"))
        if not chunk_files:
            raise ValueError("Unable to split long audio into chunks.")

        full_text_parts: list[str] = []
        for chunk_file in chunk_files:
            chunk_text = _transcribe_single_file(chunk_file, transcription_model)
            full_text_parts.append(chunk_text)

    transcript_text = "\n".join(full_text_parts).strip()
    if not transcript_text:
        raise ValueError("Transcription returned empty text after chunk processing.")

    return transcript_text
