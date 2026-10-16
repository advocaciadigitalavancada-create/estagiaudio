"""
estagiaudio.transcription
~~~~~~~~~~~~~~~~~~~~~~~~~
Speech-to-Text transcription module for Estagiaúdio.
"""

from estagiaudio.transcription.engine import (
    FasterWhisperTranscriber,
    SUPPORTED_MODELS,
    WhisperEngineConfig,
    WhisperTranscriber,
)
from estagiaudio.transcription.timestamp import (
    extract_all_word_timestamps,
    extract_word_timestamps_from_segment,
    normalize_word_timestamp,
)

__all__ = [
    "FasterWhisperTranscriber",
    "WhisperTranscriber",
    "WhisperEngineConfig",
    "SUPPORTED_MODELS",
    "extract_all_word_timestamps",
    "extract_word_timestamps_from_segment",
    "normalize_word_timestamp",
]
