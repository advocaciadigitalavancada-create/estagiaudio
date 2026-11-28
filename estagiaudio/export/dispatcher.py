"""
estagiaudio.export.dispatcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unified export dispatcher, format expansion, and file-lock fallback handling.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

from estagiaudio.constants import DEFAULT_EXPORT_SEQUENCE
from estagiaudio.export.docx_exporter import export_docx
from estagiaudio.export.json_exporter import export_json
from estagiaudio.export.pdf_exporter import export_pdf
from estagiaudio.export.txt_exporter import export_txt
from estagiaudio.models import TranscriptionResult

T = TypeVar("T")

_EXPORTER_MAP: Dict[str, Callable[[TranscriptionResult, Path], object]] = {
    "docx": export_docx,
    "pdf": export_pdf,
    "txt": export_txt,
    "json": export_json,
}


def expand_export_formats(formats: Sequence[str]) -> List[str]:
    """Expands 'all' into canonical export formats while preserving order and uniqueness."""
    expanded: List[str] = []
    for fmt in formats:
        fmt_norm = fmt.lower().strip()
        if fmt_norm == "all":
            for sub_fmt in DEFAULT_EXPORT_SEQUENCE:
                if sub_fmt not in expanded:
                    expanded.append(sub_fmt)
        elif fmt_norm and fmt_norm not in expanded:
            expanded.append(fmt_norm)
    return expanded


def export_transcription(result: TranscriptionResult, output_path: Path, fmt: str) -> Path:
    """Exports a TranscriptionResult to the requested format at output_path."""
    fmt_lower = fmt.lower().strip()
    exporter = _EXPORTER_MAP.get(fmt_lower)
    if exporter is None:
        raise ValueError(f"Formato de exportação não suportado: '{fmt}'.")
    exporter(result, output_path)
    return output_path


def save_with_lock_fallback(
    write_fn: Callable[[Path], T],
    target_path: Path,
    on_fallback: Optional[Callable[[Path, Path], None]] = None,
) -> Tuple[T, Path, bool]:
    """
    Executes write_fn(target_path); if locked by another process (PermissionError/OSError),
    retries with '<stem> (novo)<suffix>' and returns (result, final_path, used_fallback).
    """
    try:
        res = write_fn(target_path)
        return res, target_path, False
    except (PermissionError, OSError):
        fallback_path = target_path.with_name(f"{target_path.stem} (novo){target_path.suffix}")
        res = write_fn(fallback_path)
        if on_fallback is not None:
            on_fallback(target_path, fallback_path)
        return res, fallback_path, True
