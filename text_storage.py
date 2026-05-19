from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEXT_SAVE_DIR = BASE_DIR / "saved_text"


def _date_folder_name(now: datetime) -> str:
    return now.strftime("%B_%d_%Y")


def _next_file_index(day_folder: Path) -> int:
    current_max = 0
    for file_path in day_folder.glob("*.txt"):
        try:
            prefix = file_path.stem.split("_", 1)[0]
            current_max = max(current_max, int(prefix))
        except (ValueError, IndexError):
            continue
    return current_max + 1


def save_transcript_text(transcript_text: str, audio_path: Path, session_name: str) -> Path:
    now = datetime.now()
    day_folder = TEXT_SAVE_DIR / _date_folder_name(now)
    day_folder.mkdir(parents=True, exist_ok=True)

    file_index = _next_file_index(day_folder)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    transcript_path = day_folder / f"{file_index}_{timestamp}.txt"

    header = (
        f"Session: {session_name}\n"
        f"Audio file: {audio_path.name}\n"
        f"Saved at: {now.isoformat()}\n\n"
    )
    transcript_path.write_text(header + transcript_text, encoding="utf-8")

    return transcript_path


def list_saved_text_files() -> list[Path]:
    if not TEXT_SAVE_DIR.exists():
        return []

    files = [path for path in TEXT_SAVE_DIR.rglob("*.txt") if path.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def resolve_text_file(path_input: str) -> Path:
    path = Path(path_input).expanduser()
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")

    return path


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")
