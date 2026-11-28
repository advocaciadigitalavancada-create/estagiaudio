# Project: Estagiaúdio

## Architecture
Estagiaúdio is a 100% offline, privacy-first desktop and local web application for audio and video transcription, speaker identification (diarization), timestamping by minute and second (`[HH:MM:SS - HH:MM:SS]`), and multi-format document generation (.DOCX, .PDF, .TXT, .JSON).

### Core Components
```
[User Input: Audio/Video (.opus, .ogg, .mp3, .wav, .m4a, .aac, .mp4, .mkv, .webm)]
                               │
                               ▼
     ┌──────────────────────────────────────────────────┐
     │ M1: Ingestion & Audio Pipeline (estagiaudio.audio) │
     │  - Magic byte validation & FFprobe metadata      │
     │  - FFmpeg conversion -> 16kHz Mono 16-bit WAV    │
     └─────────────────────────┬────────────────────────┘
                               │
                               ▼
     ┌──────────────────────────────────────────────────┐
     │ M2: STT & Diarization Engine                     │
     │  - faster-whisper (tiny -> large-v3, int8/fp16)  │
     │  - Word-level timestamps (start, end, word)      │
     │  - 100% Offline Diarization (VAD + MFCC + AHC)  │
     │  - Minutagem Alignment [HH:MM:SS - HH:MM:SS]     │
     └─────────────────────────┬────────────────────────┘
                               │
                               ▼
     ┌──────────────────────────────────────────────────┐
     │ M3: Document Exporters (estagiaudio.export)      │
     │  - DOCX: Styled tables, metadata & dialogue      │
     │  - PDF: ReportLab with NumberedCanvas headers    │
     │  - TXT: Clean formatted plain text minutagem     │
     │  - JSON: Strict schema (word/original/start/end) │
     └─────────────────────────┬────────────────────────┘
                               │
                               ▼
     ┌──────────────────────────────────────────────────┐
     │ M4: Delivery Interfaces                          │
     │  - Web UI: FastAPI + Zero-CDN HTML5/CSS/JS       │
     │    (Drag-drop, Rename speakers, Sync audio seek) │
     │  - CLI: main.py with full argument flags         │
     │  - Launcher: app.py (Uvicorn + auto browser open)│
     └──────────────────────────────────────────────────┘
```

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Format Ingestion | Accept .opus, .ogg, .mp3, .wav, .m4a, .aac, .mp4, .mkv, .webm | M1 | R1 |
| 2 | Audio Normalization | Convert any media to 16kHz mono 16-bit PCM WAV via local FFmpeg | M1 | R1 |
| 3 | Metadata Probing | Extract duration, sample rate, channels, codec via FFprobe JSON | M1 | R1 |
| 4 | Corrupted File Guard | Magic bytes and FFprobe validation with graceful error reporting | M1 | R1 |
| 5 | Whisper STT Engine | faster-whisper inference with CTranslate2 & PyTorch fallback | M2 | R2 |
| 6 | Whisper Models | Support `tiny`, `base`, `small`, `medium`, `large-v3` models | M2 | R2 |
| 7 | Word-Level Timestamps | Generate `start`, `end`, `word`, `original` for every word | M2 | R2 |
| 8 | Language Detection | Portuguese default with automatic language detection option | M2 | R2 |
| 9 | 100% Offline Diarization | Zero-token acoustic clustering (VAD, 128-D MFCC, Cosine AHC) | M2 | R3 |
| 10 | Speaker Count Modes | Auto-detect speaker count via Silhouette ($K^*$) or user $K$ | M2 | R3 |
| 11 | Minutagem Formatting | Align words to speakers into `[HH:MM:SS - HH:MM:SS]` intervals | M2 | R3 |
| 12 | DOCX Exporter | python-docx styled document with metadata, speaker stats & dialogue | M3 | R4 |
| 13 | PDF Exporter | ReportLab document with `NumberedCanvas` ("Página X de Y") | M3 | R4 |
| 14 | TXT Exporter | Plain text transcript with speaker tags and minutagem | M3 | R4 |
| 15 | JSON Exporter | Strict technical schema with word-level and segment metadata | M3 | R4 |
| 16 | FastAPI Server | Local REST API on `127.0.0.1:8000` with audio streaming (HTTP 206) | M4 | R5 |
| 17 | Zero-CDN Web UI | 100% offline HTML5/CSS/JS frontend without external network calls | M4 | R5 |
| 18 | Dynamic Speaker Rename | Real-time speaker name editing reflecting in UI and export payloads | M4 | R5 |
| 19 | Synchronized Audio Player | Click timestamp to seek audio, speed controls (0.5x to 2.0x) | M4 | R5 |
| 20 | 1-Click Downloads | Instant downloads for DOCX, PDF, TXT, JSON from browser | M4 | R5 |
| 21 | Standalone CLI | `main.py` command line interface for direct batch/terminal runs | M4 | R5 |
| 22 | Desktop Launcher | `app.py` script starting server and opening default browser | M4 | R5 |
| 23 | E2E Test Suite | Comprehensive test suite (Tiers 1-4) in Python 3.13 | E2E Track | All |
| 24 | Adversarial Hardening | Coverage verification and stress testing (Tier 5) | Final M5 | All |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Audio Ingestion & Preprocessing | `estagiaudio/audio/` (probe, converter, validators) | none | DONE |
| M2 | STT & Diarization Engine | `estagiaudio/transcription/`, `estagiaudio/diarization/`, `estagiaudio/alignment/` | M1 | IN_PROGRESS |
| M3 | Document Exporters | `estagiaudio/export/` (DOCX, PDF, TXT, JSON) | M2 | PLANNED |
| M4 | Web UI, CLI & Launcher | `estagiaudio/web/`, `main.py`, `app.py` | M1, M2, M3 | PLANNED |
| E2E | E2E Testing Track | Independent requirement-driven test suite (Tiers 1-4) | none | IN_PROGRESS |
| M5 | Final Verification & Hardening | 100% E2E pass, Tier 5 adversarial tests, Forensic Audit | M4, E2E | PLANNED |

## Interface Contracts

### Audio Pipeline $\rightarrow$ STT & Diarization
```python
@dataclass
class AudioMetadata:
    duration_seconds: float
    sample_rate: int
    channels: int
    codec: str
    file_size_bytes: int
    is_video: bool

def probe_media(file_path: Path) -> AudioMetadata: ...
def convert_to_wav(input_path: Path, output_wav_path: Path) -> Path: ...
```

### STT & Diarization $\rightarrow$ Exporters & Web UI
```python
class WordTimestamp(BaseModel):
    word: str
    original: str
    start: float  # seconds
    end: float    # seconds
    probability: float = 1.0

class DialogueBlock(BaseModel):
    speaker: str  # "Locutor 1", etc.
    start: float  # seconds
    end: float    # seconds
    timestamp_display: str  # "[HH:MM:SS - HH:MM:SS]"
    text: str
    words: List[WordTimestamp]

class SpeakerStats(BaseModel):
    speaker: str
    turn_count: int
    total_speech_time: float
    percentage_speech: float

class TranscriptionMetadata(BaseModel):
    filename: str
    duration_seconds: float
    formatted_duration: str
    language: str
    model_size: str
    speakers_detected: int
    transcribed_at: str

class TranscriptionResult(BaseModel):
    job_id: str
    metadata: TranscriptionMetadata
    speakers: List[SpeakerStats]
    dialogue: List[DialogueBlock]
    words: List[WordTimestamp]
    raw_text: str
```

### Exporters Signature Contract
```python
def export_docx(result: TranscriptionResult, output_path: Path) -> Path: ...
def export_pdf(result: TranscriptionResult, output_path: Path) -> Path: ...
def export_txt(result: TranscriptionResult, output_path: Path) -> Path: ...
def export_json(result: TranscriptionResult, output_path: Path) -> Path: ...
```

## Code Layout
```
Estagiaudio/
├── estagiaudio/
│   ├── __init__.py
│   ├── constants.py                # Centralized media extensions, formats & MIME types
│   ├── paths.py                    # Canonical project root & runtime directory paths
│   ├── models.py                   # Pydantic core data schemas
│   ├── pipeline.py                 # Shared ingestion -> STT -> diarization -> export pipeline
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── probe.py                # FFprobe metadata & magic byte validation
│   │   ├── converter.py            # FFmpeg conversion to 16kHz mono WAV
│   │   └── exceptions.py           # AudioProcessingError, UnsupportedFormatError
│   ├── transcription/
│   │   ├── __init__.py
│   │   ├── engine.py               # faster-whisper loader & transcriber
│   │   ├── legal_normalizer.py     # Legal & phonetic text normalization
│   │   ├── sanitizer.py            # Anti-hallucination & loop pruning
│   │   └── timestamp.py            # Word-level timestamp extraction
│   ├── diarization/
│   │   ├── __init__.py
│   │   ├── vad.py                  # Offline Voice Activity Detection
│   │   ├── features.py             # 128-D MFCC + Pitch F0 acoustic feature extractor
│   │   └── cluster.py              # Cosine Agglomerative Hierarchical Clustering
│   ├── alignment/
│   │   ├── __init__.py
│   │   ├── aligner.py              # Word-to-speaker alignment & dialogue block merging
│   │   └── minutagem.py            # [HH:MM:SS - HH:MM:SS] formatter
│   ├── export/
│   │   ├── __init__.py
│   │   ├── dispatcher.py           # Unified format expansion, export dispatch & lock fallback
│   │   ├── docx_exporter.py        # python-docx styled export
│   │   ├── pdf_exporter.py         # ReportLab NumberedCanvas export
│   │   ├── txt_exporter.py         # Plain text formatted export
│   │   └── json_exporter.py        # Technical schema JSON export
│   ├── quality/
│   │   ├── __init__.py
│   │   └── sampler.py              # QA spot-check sampler
│   ├── whatsapp/
│   │   ├── __init__.py
│   │   ├── parser.py               # WhatsApp chat & ZIP extraction/parsing
│   │   ├── transcriber.py          # Cached WhatsApp audio transcriber (Whisper/Gemini)
│   │   ├── pipeline.py             # WhatsApp Ata orchestrator
│   │   ├── docx_ata_exporter.py    # DOCX Ata exporter
│   │   ├── pdf_ata_exporter.py     # PDF Ata exporter
│   │   └── verifier.py             # Optional literalness audit
│   ├── desktop/
│   │   ├── __init__.py
│   │   ├── launcher.py             # Uvicorn + browser opener logic
│   │   ├── watcher.py              # Single-instance folder monitor
│   │   ├── drop_handler.py         # Drag-and-drop & double-click handler
│   │   └── shortcuts.py            # Windows Desktop/Startup .lnk generator
│   └── web/
│       ├── __init__.py
│       ├── app.py                  # FastAPI application & REST endpoints
│       ├── schemas.py              # Pydantic request schemas
│       ├── jobs.py                 # Thread-safe JobRecord registry & mutations
│       ├── streaming.py            # HTTP 206 Partial Content byte-range streaming
│       ├── static/
│       │   ├── css/style.css       # 100% offline CSS (system fonts, dark/light theme)
│       │   └── js/app.js           # 100% offline JS (drag-drop, rename, player sync)
│       └── templates/
│           └── index.html          # Clean offline HTML5 template
├── tests/
│   ├── e2e/                        # E2E Test Suite (Tiers 1-5)
│   ├── unit/                       # Unit test suites per module
│   └── conftest.py                 # Shared fixtures & test media generators
├── main.py                         # Thin CLI entrypoint
├── app.py                          # Thin desktop web launcher entrypoint
├── watcher.py                      # Thin folder watcher entrypoint
├── drop_handler.py                 # Thin drag-and-drop entrypoint
├── criar_atalhos.py                # Thin Windows shortcut creator entrypoint
├── requirements.txt                # Python dependencies
├── PROJECT.md                      # Project blueprint & milestones
└── TEST_INFRA.md                   # E2E Test infrastructure specification
```
