# E2E Test Infra: Estagiaúdio

## Test Philosophy
- **Requirement-Driven & Opaque-Box**: Tests are derived strictly from `ORIGINAL_REQUEST.md` (R1-R5) and acceptance criteria, independent of internal module implementation.
- **100% Offline & Privacy Validation**: Ensure zero network egress calls (0 CDN, 0 external APIs, 0 cloud endpoints).
- **Progressive Testability**: Verification mechanisms do not depend on features more complex than what is being tested.

## Test Architecture
- **Framework**: `pytest` running on Python 3.13 / 3.14.
- **Location**: `tests/e2e/` and `tests/unit/`.
- **Harness**: Mock & synthetic media generators creating valid WAV/MP3/Opus files with known tones and speech signals without network dependencies.
- **Execution Command**: `pytest -v tests/`

## Feature Inventory Coverage Matrix
| # | Feature | Category | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---------|----------|:------:|:------:|:------:|:------:|
| 1 | Ingestion (.opus, .ogg, .mp3, .wav, .m4a, .aac, .mp4, .mkv, .webm) | Audio | 5 | 5 | ✓ | ✓ |
| 2 | Normalization to 16kHz mono WAV | Audio | 5 | 5 | ✓ | ✓ |
| 3 | Metadata Probing (FFprobe) | Audio | 5 | 5 | ✓ | ✓ |
| 4 | Corrupted & Silent Media Handling | Audio | 5 | 5 | ✓ | ✓ |
| 5 | Whisper STT Inference (faster-whisper) | STT | 5 | 5 | ✓ | ✓ |
| 6 | Whisper Model Sizes (tiny to large-v3) | STT | 5 | 5 | ✓ | ✓ |
| 7 | Word-Level Timestamps (start, end, word) | STT | 5 | 5 | ✓ | ✓ |
| 8 | Portuguese Default & Language Detection | STT | 5 | 5 | ✓ | ✓ |
| 9 | 100% Offline Diarization (VAD + MFCC + AHC) | Diarization | 5 | 5 | ✓ | ✓ |
| 10 | Speaker Count (Auto Silhouette vs Fixed K) | Diarization | 5 | 5 | ✓ | ✓ |
| 11 | Minutagem Alignment [HH:MM:SS - HH:MM:SS] | Alignment | 5 | 5 | ✓ | ✓ |
| 12 | DOCX Exporter (Tables, Metadata, Dialogues) | Export | 5 | 5 | ✓ | ✓ |
| 13 | PDF Exporter (ReportLab NumberedCanvas) | Export | 5 | 5 | ✓ | ✓ |
| 14 | TXT Exporter (Plain text with Minutagem) | Export | 5 | 5 | ✓ | ✓ |
| 15 | JSON Exporter (Strict Technical Schema) | Export | 5 | 5 | ✓ | ✓ |
| 16 | FastAPI REST Server & Audio Stream 206 | Web | 5 | 5 | ✓ | ✓ |
| 17 | Zero-CDN Offline UI (Local CSS/JS/SVG) | Web | 5 | 5 | ✓ | ✓ |
| 18 | Dynamic Speaker Renaming Tool | Web | 5 | 5 | ✓ | ✓ |
| 19 | Synchronized Audio Player & Speed Controls | Web | 5 | 5 | ✓ | ✓ |
| 20 | 1-Click Multi-Format Export Downloads | Web | 5 | 5 | ✓ | ✓ |
| 21 | Standalone CLI (`main.py`) | CLI | 5 | 5 | ✓ | ✓ |
| 22 | Desktop Launcher (`app.py`) | Launcher | 5 | 5 | ✓ | ✓ |

## Test Tier Definitions

### Tier 1: Feature Coverage (Isolated Happy Path)
- Verify each feature operates correctly in isolation with standard valid inputs.
- Minimum 5 test cases per feature.

### Tier 2: Boundary & Corner Cases
- Test at limits and unusual conditions: empty files, zero-duration audio, single-sample audio, 10+ speakers, rapid speaker switching, special characters in speaker names, missing FFmpeg fallback.
- Minimum 5 test cases per feature.

### Tier 3: Cross-Feature Interaction (Pairwise Coverage)
- Integration between Ingestion + Whisper + Diarization + Alignment + Exporters.
- Dynamic speaker renaming reflecting immediately in DOCX, PDF, TXT, JSON exports.
- Fast seeking on audio streaming endpoint across converted formats.

### Tier 4: Real-World Application Workloads
- Complete end-to-end workflow: Upload WhatsApp voice note (`.opus`), run transcription with auto-detected speakers, rename speakers, seek audio at multiple timestamps, download all 4 export files and verify their binary/text validity.
- Complete CLI workflow: `python main.py interview.mp4 --model base --language pt --output-dir ./out --format all`

### Tier 5: Adversarial Hardening (Initiated in Phase 3)
- White-box branch coverage, malformed payloads, concurrent job stress testing, memory leak detection.
