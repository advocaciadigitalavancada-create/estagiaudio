"""
Estagiaúdio
~~~~~~~~~~~
100% offline, privacy-first local desktop/web application for audio and video
transcription with speaker identification (diarization), timestamping by minutes
and seconds, and export to DOCX, PDF, TXT, and JSON.
"""

__version__ = "0.1.0"

from estagiaudio.models import (
    AudioMetadata,
    DialogueBlock,
    IngestionResult,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)

__all__ = [
    "__version__",
    "AudioMetadata",
    "WordTimestamp",
    "DialogueBlock",
    "SpeakerStats",
    "TranscriptionMetadata",
    "TranscriptionResult",
    "IngestionResult",
]
