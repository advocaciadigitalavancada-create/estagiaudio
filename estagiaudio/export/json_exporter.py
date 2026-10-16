"""
estagiaudio.export.json_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
JSON exporter for Estagiaúdio transcription results.
Generates strictly compliant JSON files according to the technical schema,
including word-level timestamps and speaker minutagem dialogue blocks.
"""

from pathlib import Path
from typing import Union
from estagiaudio.models import TranscriptionResult


def export_json(result: TranscriptionResult, output_path: Union[str, Path]) -> Path:
    """
    Exports a TranscriptionResult to a formatted UTF-8 JSON file.

    Args:
        result: TranscriptionResult instance.
        output_path: Target path for the .json file.

    Returns:
        Path to the written .json file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    json_str = result.to_json_str(indent=2)
    target.write_text(json_str, encoding="utf-8")
    return target
