"""
estagiaudio.audio.exceptions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive domain exception hierarchy for Estagiaúdio audio ingestion,
probing, validation, and conversion pipelines.
"""

from typing import Optional, Sequence


class EstagiaudioError(Exception):
    """Base exception for all Estagiaúdio domain errors."""
    pass


class AudioProcessingError(EstagiaudioError):
    """Base exception for all audio ingestion, probing, and conversion errors."""
    pass


class FFmpegNotFoundError(AudioProcessingError):
    """Raised when ffmpeg or ffprobe executable is not found in system PATH."""

    def __init__(self, binary_name: str = "ffmpeg"):
        self.binary_name = binary_name
        super().__init__(
            f"Required binary '{binary_name}' was not found in system PATH. "
            f"Please ensure FFmpeg is installed and accessible."
        )


class FFmpegExecutionError(AudioProcessingError):
    """Raised when an ffmpeg/ffprobe subprocess execution fails with non-zero exit code."""

    def __init__(self, command: str, exit_code: int, stderr: str):
        self.command = command
        self.exit_code = exit_code
        self.stderr = stderr.strip()
        super().__init__(
            f"FFmpeg execution failed (exit code {exit_code}).\n"
            f"Command: {command}\n"
            f"Error details: {self.stderr}"
        )


class MediaValidationError(AudioProcessingError):
    """Base exception for media file validation failures."""
    pass


class UnsupportedFormatError(MediaValidationError):
    """Raised when a file extension or container format is not supported."""

    def __init__(self, format_or_ext: str, supported_formats: Optional[Sequence[str]] = None):
        self.format_or_ext = format_or_ext
        self.supported_formats = tuple(supported_formats) if supported_formats else ()
        msg = f"Unsupported media format or extension: '{format_or_ext}'."
        if self.supported_formats:
            msg += f" Supported formats: {', '.join(self.supported_formats)}."
        super().__init__(msg)


class CorruptedFileError(MediaValidationError):
    """Raised when a media file is corrupted, truncated, or has malformed headers."""

    def __init__(self, file_path: str, reason: str = "File is corrupted or cannot be parsed"):
        self.file_path = str(file_path)
        self.reason = reason
        super().__init__(f"Media file '{self.file_path}' is corrupted or invalid: {reason}")


class CorruptedMediaError(CorruptedFileError):
    """Alias/subclass of CorruptedFileError for audio processing and decoding failures."""
    pass


class EmptyFileError(CorruptedFileError):
    """Raised when an input media file has 0 bytes."""

    def __init__(self, file_path: str):
        super().__init__(file_path, "File is empty (0 bytes).")


class MissingAudioStreamError(MediaValidationError):
    """Raised when a media container has no audio streams (e.g. silent video)."""

    def __init__(self, file_path: str, has_video: bool = False):
        self.file_path = str(file_path)
        self.has_video = has_video
        msg = f"Media file '{self.file_path}' does not contain any audio stream."
        if has_video:
            msg += " File is a silent video with no audio track."
        super().__init__(msg)


class NoAudioStreamError(MissingAudioStreamError):
    """Alias/subclass of MissingAudioStreamError."""
    pass


class InvalidAudioDurationError(CorruptedFileError):
    """Raised when an audio stream has zero, negative, or unresolvable duration."""

    def __init__(self, file_path: str, duration: float = 0.0):
        self.duration = duration
        super().__init__(file_path, f"Audio duration is invalid or zero ({duration:.3f}s).")


class ConversionTimeoutError(AudioProcessingError):
    """Raised when FFmpeg conversion exceeds the configured timeout."""

    def __init__(self, message: str = "FFmpeg conversion timed out"):
        super().__init__(message)


class AudioConversionError(AudioProcessingError):
    """Raised when audio conversion to 16kHz mono WAV fails."""

    def __init__(self, input_path: str, output_path: str, reason: str):
        self.input_path = str(input_path)
        self.output_path = str(output_path)
        self.reason = reason
        super().__init__(
            f"Failed to convert '{self.input_path}' to WAV at '{self.output_path}': {reason}"
        )
