"""
estagiaudio.alignment
~~~~~~~~~~~~~~~~~~~~~
Word-to-speaker alignment, minutagem formatting, and dialogue turn consolidation.
"""

from estagiaudio.alignment.aligner import (
    SpeechAligner,
    build_transcription_result,
)
from estagiaudio.alignment.minutagem import (
    format_interval,
    format_seconds_to_hhmmss,
)

__all__ = [
    "SpeechAligner",
    "build_transcription_result",
    "format_seconds_to_hhmmss",
    "format_interval",
]
