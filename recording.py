import shutil
import signal
import subprocess
import sys
from pathlib import Path


def _ensure_ffmpeg_installed() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required for live recording. Install it with: brew install ffmpeg"
        )


def _build_record_command(
    output_path: Path,
    audio_input: str | None,
    sample_rate: int,
    channels: int,
) -> list[str]:
    if sys.platform == "darwin":
        # avfoundation input syntax is "<video_device>:<audio_device>".
        # Use no video and audio device index (default 0).
        audio_device = audio_input if audio_input is not None else "0"
        input_source = f":{audio_device}"
        return [
            "ffmpeg",
            "-y",
            "-f",
            "avfoundation",
            "-i",
            input_source,
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            str(output_path),
        ]

    if sys.platform.startswith("linux"):
        input_source = audio_input if audio_input is not None else "default"
        return [
            "ffmpeg",
            "-y",
            "-f",
            "pulse",
            "-i",
            input_source,
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            str(output_path),
        ]

    if sys.platform.startswith("win"):
        input_source = audio_input if audio_input is not None else "audio=Microphone"
        return [
            "ffmpeg",
            "-y",
            "-f",
            "dshow",
            "-i",
            input_source,
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            str(output_path),
        ]

    raise RuntimeError(f"Unsupported platform for live recording: {sys.platform}")


def record_microphone_until_interrupt(
    output_path: Path,
    audio_input: str | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> None:
    _ensure_ffmpeg_installed()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = _build_record_command(output_path, audio_input, sample_rate, channels)

    print("Recording started. Speak now.")
    print("Press Ctrl+C once to stop recording and continue to transcription.")

    process = subprocess.Popen(command)
    try:
        process.wait()
    except KeyboardInterrupt:
        print("\nStopping recording...")
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)

    if process.returncode not in (0, 255):
        raise RuntimeError(f"Recording process failed with exit code {process.returncode}")
