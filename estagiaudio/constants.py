"""
estagiaudio.constants
~~~~~~~~~~~~~~~~~~~~~
Centralized media extensions, export formats, and MIME type definitions.
"""

from typing import Dict, Set, Tuple

SUPPORTED_MEDIA_EXTS: Set[str] = {
    ".opus",
    ".ogg",
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".mp4",
    ".mkv",
    ".webm",
}

SUPPORTED_EXPORT_FORMATS: Set[str] = {"docx", "pdf", "txt", "json"}

DEFAULT_EXPORT_SEQUENCE: Tuple[str, ...] = ("docx", "pdf", "txt", "json")

EXPORT_MIME_TYPES: Dict[str, str] = {
    "json": "application/json",
    "txt": "text/plain; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}

MEDIA_MIME_TYPES: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".opus": "audio/opus",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}
