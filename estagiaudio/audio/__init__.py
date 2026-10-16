"""
estagiaudio.audio
~~~~~~~~~~~~~~~~~
Audio ingestion, validation, metadata probing, and conversion module for Estagiaúdio.
"""

from estagiaudio.audio.exceptions import (
    AudioConversionError,
    AudioProcessingError,
    ConversionTimeoutError,
    CorruptedFileError,
    CorruptedMediaError,
    EmptyFileError,
    EstagiaudioError,
    FFmpegExecutionError,
    FFmpegNotFoundError,
    InvalidAudioDurationError,
    MediaValidationError,
    MissingAudioStreamError,
    NoAudioStreamError,
    UnsupportedFormatError,
)
from estagiaudio.audio.probe import (
    ALLOWED_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    check_magic_bytes,
    get_ffprobe_executable,
    parse_audio_metadata,
    probe_media,
    run_ffprobe_json,
    validate_magic_bytes,
    validate_media_file,
)
from estagiaudio.audio.converter import (
    convert_to_wav,
    format_duration,
    get_ffmpeg_executable,
    ingest_audio,
    ingest_media,
)

__all__ = [
    # Probing & Validation
    "probe_media",
    "validate_media_file",
    "validate_magic_bytes",
    "check_magic_bytes",
    "run_ffprobe_json",
    "parse_audio_metadata",
    "get_ffprobe_executable",
    "SUPPORTED_EXTENSIONS",
    "ALLOWED_EXTENSIONS",
    # Conversion
    "convert_to_wav",
    "ingest_media",
    "ingest_audio",
    "format_duration",
    "get_ffmpeg_executable",
    # Exceptions
    "EstagiaudioError",
    "AudioProcessingError",
    "FFmpegNotFoundError",
    "FFmpegExecutionError",
    "MediaValidationError",
    "UnsupportedFormatError",
    "CorruptedFileError",
    "CorruptedMediaError",
    "EmptyFileError",
    "MissingAudioStreamError",
    "NoAudioStreamError",
    "InvalidAudioDurationError",
    "ConversionTimeoutError",
    "AudioConversionError",
]
