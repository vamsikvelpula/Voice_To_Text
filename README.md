# Voice to Text RAG (OpenAI)

This project records class audio, converts it to text, summarizes it, and then answers follow-up questions from transcript context only.

If a question is out of transcript context, it responds with:

`I don't know, please ask based on the text information only.`

## File Structure

1. `main.py` -> main app runner
2. `audio_to_text.py` -> audio to text conversion
3. `recording.py` -> live microphone recording until `Ctrl+C`
4. `text_storage.py` -> date-wise transcript text storage
5. `cache_manager.py` -> transcription and answer cache

## Setup

```bash
cd /Users/vamsikrishna/Downloads/Practice/Rag/Voice_to_text
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set API key in `.env` or env var:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

Install ffmpeg for live recording:

```bash
brew install ffmpeg
```

## One-Command Live Flow

Run this and recording starts immediately:

```bash
python main.py
```

Flow:
1. Recording starts from microphone.
2. Press `Ctrl+C` once to stop recording.
3. Audio is transcribed and saved date-wise as text.
4. Detailed summary is generated.
5. Interactive Q&A chat starts.
6. Type `exit` or `done` to end the app session.

## Explicit Live Command (Optional)

```bash
python main.py record-live --session-name "class_live_1"
```

## Existing Commands

```bash
python main.py ingest-audio --audio-path "/path/to/audio.mp3" --session-name "class1"
python main.py ask --session-name "class1" --question "Give detailed summary"
python main.py chat --session-name "class1"
python main.py list-texts
python main.py show-text --file-path "/absolute/path/to/saved_text/...txt"
```

## Storage

- Date-wise transcripts:
  - `saved_text/May_07_2026/1_20260507_120501.txt`
- Recordings:
  - `recordings/<session_name>.wav`
- Vector DB:
  - `db/<session_name>/`
- Cache:
  - `cache/transcriptions/`
  - `cache/answers/`
