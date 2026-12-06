# Chatbot V13 — DIAMOND wording and routing

V13 runs the German DIAMOND-G 1.5.02 mood interview locally. Clinical questions and probes are drawn from a page-indexed register. The participant also sees study instructions, short acknowledgements, episode labels and safety messages. Two study controls ask whether an earlier episode can be discussed.

## Start the local interview

Start Ollama with `gemma3:4b` installed. Run `./Start_V13_Local.command` and open `http://127.0.0.1:5057`. The launcher looks for a V13 Python environment, then the existing V8 Mac environment. Set `V13_PYTHON` for another installation. With no application database configured, the launcher creates a development SQLite database under `.runtime/`.

For a supervised single-session interview, run `DIAMOND_REVIEW_CONSOLE=1 ./Start_V13_Local.command`. Keep the licensed PDF open. A clinician enters judgments in the launcher terminal while the participant request waits. An open judgment is retained as pending. The default unattended workflow continues evidence collection using project routing. The two workflows can therefore visit different questions.

## Verify the release

1. Install the project dependencies and pytest. For the source comparison also install pdfplumber. Use the same licensed German PDF as the study.
2. Run `python scripts/verify_diamond_pdf.py /path/to/DIAMOND_1.5.02_komplett.pdf`. It checks the PDF fingerprint, printed page, wording and punctuation after line-wrap whitespace is normalized. The active guide also checks each clinical field against the register at startup.
3. Run `DATABASE_URL=sqlite:// python -m pytest -q tests/test_v13_delivery.py`. These tests use the V13 guide. The V11 fixture in the older mood and orchestrator tests preserves the previous contract.
4. With Ollama running, execute `python scripts/run_patient_agent_demo.py --runs 3 --limit 110 --out session_records/p1`. Every session gets a new directory. Read the final turn for completion or a pause. The cap bounds runtime. Use `python scripts/replay_conversation_cases.py --out session_records/replay.jsonl` for repeated fixed cases.
5. Compare complete turns, including participant feedback, with the original PDF and study protocol. Use [the clinical review register](docs/clinical-review.csv) and [the empathy review sheet](docs/empathy-review.csv). The register in this release awaits independent DIAMOND-trained sign-off.

See [the V13 change report](docs/Chatbot-V13.md) for measured results, remaining differences, and the previous audit.

## Build your own voice assistant and run it locally: Whisper + Ollama + Piper

> Original article: https://blog.duy-huynh.com/build-your-own-voice-assistant-and-run-it-locally/
>
> **Updated for this project (Step 4 of the project plan)**: now using [Piper](https://github.com/OHF-Voice/piper1-gpl), a fast, fully local, open-source neural TTS engine, instead of Chatterbox — Chatterbox speaks German with a noticeable English accent, and this project doesn't need its voice-cloning or emotion controls. See `backend/tts.py` for details.
>
> The original implementation using Bark has been preserved in the `archive-2025-05-29` branch for reference.

[![BuyMeACoffee](https://raw.githubusercontent.com/pachadotdev/buymeacoffee-badges/main/bmc-yellow.svg)](https://www.buymeacoffee.com/vndee)


After my latest post about how to build your own RAG and run it locally. Today, we're taking it a step further by not only implementing the conversational abilities of large language models but also adding listening and speaking capabilities. The idea is straightforward: we are going to create a voice assistant reminiscent of Jarvis or Friday from the iconic Iron Man movies, which can operate offline on your computer.

**TTS: Piper**
- 🇩🇪 **Natural German voices**: purpose-built voices, not an accented multilingual model
- 🚀 **Fast**: real-time synthesis, even on a plain CPU
- 🧩 **Simple**: one fixed voice per model — no cloning, no emotion controls, which this project doesn't need (see the project plan, Step 4)

### Techstack
First, you should set up a virtual Python environment. You have several options for this, including pyenv, virtualenv, poetry, and others that serve a similar purpose. Personally, I'll use Poetry for this tutorial due to my personal preferences. Here are several crucial libraries you'll need to install:

- **rich**: For a visually appealing console output.
- **faster-whisper**: A fast reimplementation of OpenAI's Whisper for speech-to-text conversion (same models and accuracy, runs significantly faster — see the project plan, Step 5).
- **piper-tts**: Fast, local, natural-sounding text-to-speech (German voices).
- **langchain**: A straightforward library for interfacing with Large Language Models (LLMs).
- **langchain-openai**: For connecting to OpenAI-compatible cloud LLM providers like [MiniMax](https://www.minimaxi.com).
- **sounddevice**, **pyaudio**, and **speechrecognition**: Essential for audio recording and playback.

For a detailed list of dependencies, refer to the link here.

The most critical component here is the Large Language Model (LLM) backend. By default, we use **Ollama** for running LLMs locally. Alternatively, you can use **MiniMax** as a cloud LLM provider for higher-quality responses without local GPU requirements. If Ollama is new to you, I recommend checking out my previous article on offline RAG: "Build Your Own RAG and Run It Locally: Langchain + Ollama + Streamlit". Basically, you just need to download the Ollama application, pull your preferred model, and run it.

### Architecture
Okay, if everything has been set up, let's proceed to the next step. Below is the overall architecture of our application, which fundamentally comprises 3 main components:

- **Speech Recognition**: Utilizing faster-whisper (a faster reimplementation of OpenAI's Whisper), we convert spoken language into text. Whisper's training on diverse datasets ensures its proficiency across various languages and dialects.
- **Conversational Chain**: For the conversational capabilities, we'll employ the Langchain interface with a pluggable LLM backend — either a local model via Ollama (e.g., Gemma3, Llama-4) or a cloud model via [MiniMax](https://www.minimaxi.com) (MiniMax-M2.7). This setup promises a seamless and engaging conversational flow.
- **Speech Synthesizer**: The transformation of text to speech is achieved through Piper, a fast, fully local neural TTS engine with natural-sounding, purpose-built German voices.

The workflow is straightforward: record speech, transcribe to text, generate a response using an LLM, and vocalize the response using Piper.

```mermaid
flowchart TD
    A[🎤 User Speech Input] --> B[Speech Recognition<br/>faster-whisper]
    B --> C[📝 Text Transcription]
    C --> D[Conversational Chain<br/>Langchain + Ollama / MiniMax<br/>Gemma3 / Llama-4 / MiniMax-M2.7]
    D --> E[🤖 Generated Response]
    E --> F[Speech Synthesizer<br/>Chatterbox TTS]
    F --> G[🔊 Audio Output]
    G --> H[👤 User Hears Response]

    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#e8f5e8
    style D fill:#fff3e0
    style E fill:#e8f5e8
    style F fill:#f3e5f5
    style G fill:#e1f5fe
    style H fill:#fce4ec
```

### Installation

**⚠️ Important**: We strongly recommend using [uv](https://docs.astral.sh/uv/) for dependency management instead of pip with `requirements.txt`. The `requirements.txt` file was generated by `uv pip freeze` and contains pinned versions that may not install correctly across different systems.

#### Option 1: Using uv (Recommended)

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh
# or on macOS: brew install uv
# or on Windows: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Clone the repository
git clone https://github.com/vndee/local-talking-llm.git
cd local-talking-llm

# Install dependencies using uv (recommended)
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

#### Option 2: Using pip (Alternative)

If you prefer to use pip, install directly from pyproject.toml:

```bash
# Clone the repository
git clone https://github.com/vndee/local-talking-llm.git
cd local-talking-llm

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install from pyproject.toml (NOT requirements.txt)
pip install -e .
```

#### Install and Setup Ollama

```bash
# Install and start Ollama
# Follow instructions at https://ollama.ai
ollama pull gemma3  # or any other model you prefer
```

#### Setup MiniMax (Cloud LLM Alternative)

If you don't have a local GPU or prefer higher-quality cloud models, you can use [MiniMax](https://www.minimaxi.com) as the LLM backend:

1. Sign up at [MiniMax Platform](https://www.minimaxi.com) and get your API key
2. Set the environment variable:
   ```bash
   export MINIMAX_API_KEY="your-api-key-here"
   ```

No Ollama installation is needed when using MiniMax — the LLM runs in the cloud while TTS and STT still run locally.

### Usage

#### One-time setup: download a Piper voice
Before running the voice condition for the first time, download the German voice (only needs to be done once per machine):
```bash
python -m piper.download_voices de_DE-thorsten-high --download-dir tts_models
```
Other German voices you can use instead (see `study_content/study_settings.yaml`'s `tts_voice` setting to switch): `de_DE-thorsten-medium`, `de_DE-kerstin-low`, `de_DE-eva_k-x_low`. Run `python -m piper.download_voices` with no arguments to list every available voice, in any language.

#### Basic Usage
```bash
python backend/app.py
```

#### With Custom Settings
```bash
# Use a different LLM model
python backend/app.py --model codellama

# Save generated voice samples to voices/
python backend/app.py --save-voice
```

#### With MiniMax Cloud LLM
```bash
# Use MiniMax as the LLM provider (requires MINIMAX_API_KEY env var)
python backend/app.py --provider minimax

# Use a specific MiniMax model with custom temperature
python backend/app.py --provider minimax --model MiniMax-M2.7 --temperature 0.8

# Pass API key directly
python backend/app.py --provider minimax --api-key your-api-key-here
```

### Configuration Options

- `--provider`: LLM provider (`ollama` or `minimax`, default: ollama)
- `--api-key`: API key for cloud LLM providers (or use `MINIMAX_API_KEY` env var)
- `--temperature`: LLM temperature (0.0-1.0, default: 0.7)
- `--model`: Ollama model to use (default: gemma3)
- `--language`: Language code for speech transcription (default: from `study_settings.yaml`)
- `--save-voice`: Save generated audio responses to `voices/` directory
- `--web`: Run as a local web server instead of terminal mode

The TTS voice itself (which Piper voice to speak with) is not a command-line
option — it's set via `tts_voice` in `study_content/study_settings.yaml`,
since it's a researcher setting, not a technical one.

### Implementation Details

#### TextToSpeechService with Piper
`backend/tts.py` wraps Piper — a single fixed voice model, no cloning, no
per-line emotion controls:

```python
from piper import PiperVoice

class TextToSpeechService:
    def __init__(self, voice_name: str = "de_DE-thorsten-high"):
        model_path = f"tts_models/{voice_name}.onnx"
        config_path = f"tts_models/{voice_name}.onnx.json"
        self.voice = PiperVoice.load(model_path, config_path=config_path)

    def synthesize(self, text: str):
        chunks = list(self.voice.synthesize(text))  # one chunk per sentence
        sample_rate = chunks[0].sample_rate
        audio = np.concatenate([c.audio_float_array for c in chunks])
        return sample_rate, audio
```

Why this is a good fit for a research interview: a fixed, natural-sounding
voice speaks every participant's session identically — no variability from
voice cloning or emotion heuristics to account for when analyzing results.

### Tips for Best Results

1. **Voice choice**: `de_DE-thorsten-high` is the best-quality German voice
   currently available in Piper. Female German voices (`kerstin`, `eva_k`)
   exist but only at lower quality tiers as of this writing — worth
   listening to both before committing to one for real data collection.
2. **Performance**: Piper runs in real time even on a CPU; no GPU is
   required. Consider using smaller Whisper models ("tiny" or "base") if
   transcription feels slow on your machine.

### Scaling to Production

For those aiming to elevate this application to a production-ready status, consider:

- **Performance Optimization**:
  - Use optimized inference engines (ONNX, TensorRT)
  - Implement model quantization for faster inference
  - Add caching for frequently used phrases

- **Enhanced Features**:
  - Multi-speaker support with voice profiles
  - Real-time voice conversion
  - Integration with more LLM providers
  - Web interface with real-time streaming

- **Voice Database**:
  - Create a library of voice samples
  - Implement voice selection UI
  - Add voice mixing capabilities

- **API Service**:
  - RESTful API for TTS requests
  - WebSocket support for real-time communication
  - Rate limiting and authentication

### Troubleshooting

#### Dependency Installation Issues

**Problem**: `requirements.txt` installation fails with errors like:
- `ERROR: Could not find a version that satisfies the requirement cPython==0.0.6`
- `ModuleNotFoundError: No module named 'distutils'`
- Various version conflicts

**Solution**: The `requirements.txt` file was generated by `uv pip freeze` and contains exact versions that may not work across different systems. Use one of these alternatives:

1. **Use uv (Recommended)**:
   ```bash
   uv sync
   ```

2. **Use pip with pyproject.toml**:
   ```bash
   pip install -e .
   ```

3. **Manual installation of core packages**:
   ```bash
   pip install piper-tts langchain-ollama faster-whisper sounddevice rich
   ```

#### Runtime Issues

- **CUDA out of memory**: Use CPU mode or reduce model precision
- **Microphone not working**: Check system permissions and device settings
- **Slow inference**: Ensure you're using GPU if available, consider using smaller Whisper models
- **Piper voice not found**: Make sure you ran `python -m piper.download_voices <voice-name> --download-dir tts_models` first (see the Usage section above)
- **Import errors**: Make sure you activated the virtual environment before running the app

### Conclusion

With Whisper for listening, Ollama (or MiniMax) for the conversational core, and Piper for natural German speech, this is a fully-featured voice assistant that runs entirely offline. No cloud services, no API keys, just local AI — now shaped into a modular research platform (see the project plan for the full roadmap).

### Resources

- [Piper GitHub](https://github.com/OHF-Voice/piper1-gpl)
- [Piper voice samples](https://rhasspy.github.io/piper-samples/)
- [Ollama](https://ollama.ai)
- [MiniMax Platform](https://www.minimaxi.com)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Original Blog Post](https://blog.duy-huynh.com/build-your-own-voice-assistant-and-run-it-locally/)

---
# V4 Database Architecture

<!-- EMSAG: 03.11.2026 — Document the initial PostgreSQL infrastructure and its architectural decisions. -->

## Overview

As part of the V4 architecture development, PostgreSQL was introduced as the primary relational database for persistent interview data storage.

The previous V3 implementation used a local JSON-based `SessionRecorder`. While this approach provided basic interview recording functionality, it offered limited capabilities for structured querying, relational data management, and longitudinal interview analysis.

The new database infrastructure establishes the foundation for storing participant records, interview sessions, item outcomes, original participant responses, AI-generated assessments, navigation decisions, and technical system events.

The implementation uses:

- **PostgreSQL 18.4** – Relational database management system.
- **SQLAlchemy 2.x** – Object-Relational Mapping (ORM).
- **Alembic** – Database schema migrations.
- **Psycopg 3** – PostgreSQL database driver.
- **python-dotenv** – Environment configuration.

## 1. Database Configuration

A dedicated PostgreSQL database named `local_talking_llm` was created.

| Setting | Configuration |
|---|---|
| Database | `local_talking_llm` |
| Host | `localhost` |
| Port | `5432` |
| Encoding | UTF-8 |
| Database user | `emirs` |

Database credentials are loaded from the project-root `.env` file using the `DATABASE_URL` environment variable.

The `.env` file is excluded from Git through `.gitignore`. An `.env.example` file provides the configuration template without exposing actual credentials.

**Why?**

Centralized configuration avoids hardcoded credentials, supports environment-specific settings, and reduces the risk of accidentally committing sensitive connection information.

## 2. SQLAlchemy Infrastructure

The database infrastructure is organized under `backend/database/`.

```text
backend/database/
├── __init__.py
├── base.py
├── connection.py
├── models/
│   ├── __init__.py
│   ├── participant.py
│   ├── interview_session.py
│   ├── interview_item_record.py
│   ├── participant_turn.py
│   ├── judgment_assessment.py
│   ├── navigation_decision.py
│   └── system_event.py
└── migrations/
    ├── env.py
    ├── versions/
    └── README
```

### Database connection

`connection.py` initializes the SQLAlchemy engine and `SessionLocal`.

It also provides a `test_connection()` function to verify database connectivity.

The engine uses `pool_pre_ping=True` to detect stale connections before reuse.

### Declarative base

`base.py` defines the shared SQLAlchemy `Base` class and a consistent naming convention for database constraints and indexes.

All database models inherit from this base.

**Why?**

A shared metadata structure allows SQLAlchemy and Alembic to discover all models and manage schema changes consistently.

## 3. Database Schema

The initial schema consists of seven relational tables.

| Table | Purpose |
|---|---|
| `participants` | Stores pseudonymized participant records. |
| `interview_sessions` | Stores individual interview sessions and their lifecycle. |
| `interview_item_records` | Stores item outcomes and provisional ratings. |
| `participant_turns` | Preserves original participant responses and conversational turns. |
| `judgment_assessments` | Stores structured AI-generated Judgment Agent assessments. |
| `navigation_decisions` | Records recommended and executed navigation decisions. |
| `system_events` | Stores technical events and system failures. |

### 3.1 Participants

The `participants` table stores pseudonymized participant identifiers.

Each participant has a unique pseudonym and can be associated with multiple interview sessions.

**Design rationale:** Participant identity and interview history are separated to support longitudinal data management and data minimization.

### 3.2 Interview Sessions

The `interview_sessions` table represents individual interview sessions.

It references the participant and stores the interview guide identifier, guide version, session status, and timestamps.

**Design rationale:** Preserving the guide version makes historical interviews interpretable even when guide content changes over time.

### 3.3 Interview Item Records

The `interview_item_records` table stores the final processing state of each item.

The supported statuses are:

- `answered`
- `skipped`
- `not_asked`
- `derived`
- `gate`

**Design rationale:** A skipped item represents missing information, not a negative answer. Provisional ratings are retained for clinician review and must not be treated as final clinical diagnoses.

### 3.4 Participant Turns

The `participant_turns` table stores individual conversational turns, including the question and the original participant response.

**Design rationale:** Original responses must remain separate from AI-generated interpretations. This preserves the evidence used during assessment and supports later review.

### 3.5 Judgment Assessments

The `judgment_assessments` table stores structured Judgment Agent outputs, including:

- Response intent
- Response sufficiency
- Provisional rating
- Missing information
- Evidence quotes
- Reasoning
- Validation notes

**Design rationale:** AI-generated assessments are stored separately from participant responses and clinician-confirmed conclusions.

### 3.6 Navigation Decisions

The `navigation_decisions` table records navigation recommendations and the transitions actually executed.

It distinguishes between:

- `recommended_next_item_id`
- `executed_next_item_id`

**Design rationale:** The Diagnosis Agent can recommend the next item based on the configured guide and interview evidence. The Interview Orchestrator validates the recommendation, while the InterviewGuide remains responsible for actual navigation.

This separation preserves the existing architecture and prevents an AI recommendation from directly controlling interview state.

### 3.7 System Events

The `system_events` table stores technical events such as LLM failures, database errors, and unexpected execution problems.

**Design rationale:** Technical failures must not be confused with participant responses or assessment evidence.

## 4. Relationships and Data Integrity

The initial schema establishes the following relationships:

- One participant can have multiple interview sessions.
- One interview session can contain multiple item records.
- One interview session can contain multiple participant turns.
- One interview session can contain multiple Judgment Assessments.
- One interview session can contain multiple navigation decisions.
- One interview session can contain multiple system events.

Foreign key constraints enforce relational integrity.

The initial schema also defines appropriate deletion behavior:

- `RESTRICT` for participant deletion when interview sessions still reference the participant.
- `CASCADE` for session-dependent records.
- `SET NULL` for selected optional references.

## 5. Alembic Migrations

Alembic was initialized under:

`backend/database/migrations/`

The configuration loads the database URL from `.env` and uses `Base.metadata` as its migration target.

The initial migration was generated with:

```powershell
.\.venv\Scripts\python.exe -m alembic revision --autogenerate -m "create initial database schema"
```

Generated migration:

`942f417a7d13_create_initial_database_schema.py`

The migration was reviewed and successfully applied.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

The database revision was verified using:

```powershell
.\.venv\Scripts\python.exe -m alembic current
```

Verified revision:

```text
942f417a7d13 (head)
```

**Result:** All seven initial tables were successfully created in PostgreSQL.

## 6. Architectural Principles

The database design follows these principles:

1. **Separation of concerns:** Participant records, original responses, AI assessments, navigation decisions, and technical events are stored independently.
2. **Longitudinal support:** Multiple interview sessions can be associated with one pseudonymized participant.
3. **Traceability:** AI assessments and navigation decisions can be related to their corresponding interview data.
4. **Guide integrity:** Navigation must follow the configured routing rules for the interview.
5. **Clinical responsibility:** AI-generated provisional ratings do not replace qualified clinician interpretation.
6. **Data minimization:** Pseudonymization and separation of identifying information reduce unnecessary exposure.
7. **Migration management:** Alembic provides version-controlled database schema evolution.

## 7. Implementation Status

| Component | Status |
|---|---|
| PostgreSQL installation and configuration | Completed |
| SQLAlchemy connection infrastructure | Completed |
| Environment configuration | Completed |
| Seven database models | Completed |
| Model registration and validation | Completed |
| Alembic configuration | Completed |
| Initial migration generation | Completed |
| Initial migration execution | Completed |
| PostgreSQL revision verification | Completed |
| PostgreSQL-backed SessionRecorder | Pending |
| Historical interview data retrieval | Pending |
| Evidence Analysis Agent | Available for research tracing |
| Orchestrator persistence integration | Pending |
| Clinician-facing DOCX report generation | Pending |

## 8. Next Development Phase

The next phase focuses on integrating the existing `SessionRecorder` with PostgreSQL.

The transition will preserve the existing V3 interview workflow and the responsibility of the `InterviewGuide` for interview state and navigation.

Subsequent development will address:

1. PostgreSQL-backed session persistence.
2. Historical interview data retrieval.
3. Diagnosis Agent integration with the configured guide and interview evidence.
4. Orchestrator validation and persistence.
5. Clinician-facing DOCX report generation.

**Current limitation:** The PostgreSQL infrastructure and initial schema are implemented, but the running chatbot has not yet been integrated with PostgreSQL persistence. The existing JSON-based recording mechanism remains in place until the SessionRecorder integration is implemented and tested.

