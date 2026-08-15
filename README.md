# AI Meeting Assistant with RAG

Turn any meeting recording — a YouTube link or a local audio/video file — into a
searchable, chattable meeting record. The pipeline downloads the audio,
transcribes it locally with OpenAI Whisper, then uses a Mistral LLM to produce a
title, a summary, action items, key decisions and open questions. The transcript
is embedded into a local Chroma vector store so you can ask follow-up questions
about the meeting in a chat loop.

Everything except the LLM calls runs on your machine: Whisper transcription,
`all-MiniLM-L6-v2` embeddings and the Chroma database are all local.

---

## Features

| Capability | Where it lives |
| --- | --- |
| YouTube download + local file ingestion | [utils/audio_processor.py](utils/audio_processor.py) |
| WAV conversion (mono, 16 kHz) and 5-minute chunking | [utils/audio_processor.py](utils/audio_processor.py) |
| Whisper transcription / translation, chunk by chunk | [core/transcriber.py](core/transcriber.py) |
| Map-reduce summarization + auto-generated meeting title | [core/summarizer.py](core/summarizer.py) |
| Action items, key decisions, open questions extraction | [core/extractor.py](core/extractor.py) |
| Chroma vector store (persisted to disk) | [core/vector_store.py](core/vector_store.py) |
| LCEL RAG chain for Q&A over the transcript | [core/rag.py](core/rag.py) |
| CLI pipeline + interactive chat | [test.py](test.py) |

---

## How it works

```
 YouTube URL ─┐
              ├─► process_input() ─► WAV (mono/16 kHz) ─► 5-min chunks
 local file ──┘        yt-dlp / pydub

        chunks ─► transcribe_all() ─► full transcript
                    Whisper (local)
                                          │
        ┌─────────────────────────────────┼───────────────────────────────┐
        ▼                                 ▼                               ▼
  generate_title()                 summarize()                   extract_action_items()
  (first 2 000 chars)      map-reduce over 2 000-char chunks      extract_key_decisions()
                                                                 extract_questions()
                                          │
                                          ▼
                          store_in_db(): split into 500-char chunks
                          (50 overlap) ─► MiniLM embeddings ─► Chroma
                                          │
                                          ▼
                    build_rag_chain(): retriever (k=4) │ prompt │ Mistral │ parser
                                          │
                                          ▼
                                ask_question() chat loop
```

Two chunk sizes are used on purpose: large chunks (2 000 / 200 overlap) for
summarization so the LLM sees plenty of context, small chunks (500 / 50 overlap)
for retrieval so answers stay precise.

---

## Project structure

```
ai-assisten-with-rag/
├── core/
│   ├── extractor.py      # action items, decisions, open questions
│   ├── rag.py            # LCEL RAG chain: build fresh or load from disk
│   ├── summarizer.py     # map-reduce summary + title generation
│   ├── transcriber.py    # Whisper model loading and transcription
│   └── vector_store.py   # Chroma persistence, embeddings, retriever
├── utils/
│   ├── audio_processor.py  # download, convert, chunk audio
│   └── llm_connection.py   # shared ChatMistralAI instance
├── vector_db/            # persisted Chroma collection (created on first run)
├── downloads/            # downloaded/converted audio (gitignored)
├── test.py               # CLI entry point — runs the full pipeline
├── pyproject.toml
└── .env                  # API keys (gitignored)
```

`core/` and `utils/` are implicit namespace packages — imports such as
`from core.rag import ...` resolve relative to the project root, so run
everything from the repository root.

---

## Prerequisites

- **Python 3.12** (pinned in [.python-version](.python-version); `pyproject.toml`
  requires `>=3.12,<3.13`)
- **ffmpeg** on your `PATH` — required by both Whisper and pydub
  - Windows: `winget install Gyan.FFmpeg` (or `choco install ffmpeg`)
  - macOS: `brew install ffmpeg`
  - Debian/Ubuntu: `sudo apt install ffmpeg`
- A **Mistral API key** from <https://console.mistral.ai/>
- Optional: a CUDA GPU. Whisper runs on CPU otherwise; `fp16` is enabled
  automatically when `torch.cuda.is_available()`.

---

## Setup

This project uses [uv](https://docs.astral.sh/uv/) with a committed `uv.lock`.

```bash
git clone <your-repo-url>
cd ai-assisten-with-rag

uv sync            # creates .venv and installs the locked dependency set
```

Prefer pip? `python -m venv .venv && .venv\Scripts\activate && pip install -e .`
works too, but you lose the exact lockfile pins.

### Environment variables

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here

# optional — defaults to "small"
# tiny | base | small | medium | large
WHISPER_MODEL=small
```

`MISTRAL_API_KEY` is the only key this project actually reads. `.env` is
gitignored — never commit it. If you have previously committed a key, rotate it.

`WHISPER_MODEL` trades speed for accuracy: `tiny`/`base` are fast and rough,
`medium`/`large` are noticeably more accurate but need much more RAM and time
(the model is downloaded on first use and cached under `~/.cache/whisper`).

---

## Usage

```bash
uv run test.py
```

You will be prompted for:

1. **Source** — a YouTube URL (`https://...`) or a path to a local audio/video file
2. **Language** — `english` or `hinglish`

The pipeline then prints the title, summary, action items, key decisions and
open questions, and drops you into a chat loop over the transcript:

```
💬 Chat with your meeting (type 'exit' to quit)

You: what did the team decide about the launch date?
🤖 Assistant: The team moved the launch to 12 March...
```

Type `exit`, `quit` or `q` to leave.

### Using the pipeline from your own code

```python
from dotenv import load_dotenv
from test import run_pipeline
from core.rag import ask_question

load_dotenv()

result = run_pipeline("https://www.youtube.com/watch?v=...", language="english")

print(result["title"])
print(result["summary"])
print(result["action_items"])

print(ask_question(result["rag_chain"], "Who owns the migration task?"))
```

`run_pipeline` returns a dict with `title`, `transcript`, `summary`,
`action_items`, `key_decisions`, `open_questions` and `rag_chain`.

### Re-querying a previous meeting without re-transcribing

Once a transcript has been embedded, the Chroma collection lives in
`vector_db/` and can be reloaded directly — no download, no Whisper pass:

```python
from dotenv import load_dotenv
from core.rag import load_rag_chain, ask_question

load_dotenv()
chain = load_rag_chain()
print(ask_question(chain, "What were the open questions?"))
```

---

## Configuration reference

| Setting | Default | Defined in |
| --- | --- | --- |
| Whisper model size | `small` (`WHISPER_MODEL` env var) | [core/transcriber.py:5](core/transcriber.py#L5) |
| Chat model | `mistral-small-latest` | [utils/llm_connection.py:5](utils/llm_connection.py#L5) |
| Temperature (summary / RAG) | `0.3` | [utils/llm_connection.py:5](utils/llm_connection.py#L5) |
| Temperature (extraction) | `0.2` | [core/extractor.py:11](core/extractor.py#L11) |
| Embedding model | `all-MiniLM-L6-v2` (CPU) | [core/vector_store.py:8](core/vector_store.py#L8) |
| Chroma directory / collection | `vector_db` / `meeting_transcript` | [core/vector_store.py:6-7](core/vector_store.py#L6-L7) |
| Retrieval chunks (`k`) | `4`, similarity search | [core/rag.py:13](core/rag.py#L13) |
| Audio chunk length | 5 minutes | [utils/audio_processor.py:36](utils/audio_processor.py#L36) |

---

## Known limitations

- **The vector store is a single shared collection.** Every run writes into the
  same `meeting_transcript` collection in `vector_db/`, so transcripts
  accumulate and a later Q&A session can retrieve context from an earlier
  meeting. Delete `vector_db/` between meetings, or give each meeting its own
  `COLLECTION_NAME` / `persist_directory`, if you need isolation.
- **The language argument is treated as a boolean.** `transcribe_all(chunks,
  language)` is typed `language: bool` and only checks truthiness, so any
  non-empty string — including `"english"` — puts Whisper in `translate` mode.
  In practice that means output is always translated to English, which is what
  you want for `hinglish` but is a no-op detour for English-only audio.
- **No cleanup of intermediate audio.** Downloaded files, converted WAVs and
  per-chunk WAVs stay in `downloads/` (and beside the source file) after a run.
- **Long meetings cost real API calls.** Summarization is map-reduce: one LLM
  call per 2 000-character chunk plus one combine call, then three more calls
  for extraction. Watch your Mistral usage on multi-hour recordings.
- `text.txt` in the project root is unrelated scratch content and is not read by
  any module.

## Roadmap

- Streamlit UI — `streamlit`, `streamlit-extras` and the PDF libraries
  (`reportlab`, `fpdf2`) are already declared in `pyproject.toml`, but no app
  module exists yet.
- Per-meeting collections plus a meeting picker.
- Speaker diarization so quotes can be attributed by name.
- PDF / Markdown export of the meeting report.
