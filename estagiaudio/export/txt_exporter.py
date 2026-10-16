"""
estagiaudio.export.txt_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Plain text exporter for Estagiaúdio transcription results.
Generates structured UTF-8 text files with metadata, speaker summary,
and minutagem timestamps formatted as [HH:MM:SS - HH:MM:SS].
"""

from pathlib import Path
from typing import Union
from estagiaudio.models import TranscriptionResult


def export_txt(result: TranscriptionResult, output_path: Union[str, Path]) -> Path:
    """
    Exports a TranscriptionResult to a clean, formatted plain text file.

    Args:
        result: TranscriptionResult instance.
        output_path: Target path for the .txt file.

    Returns:
        Path to the written .txt file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta = result.metadata
    lines = [
        "=" * 80,
        "ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO E MINUTAGEM",
        "=" * 80,
        f"Arquivo de Origem: {meta.filename}",
        f"Duração Total: {meta.formatted_duration}",
        f"Idioma: {meta.language}",
        f"Modelo Whisper: {meta.model_size}",
        f"Locutores Identificados: {meta.speakers_detected}",
        f"Data da Transcrição: {meta.transcribed_at}",
    ]

    if getattr(meta, "source_sha256", None):
        lines.append(f"Hash SHA-256 (Origem): {meta.source_sha256}")

    lines.extend([
        "",
        "RESUMO DE LOCUTORES:",
    ])

    if result.speakers:
        for s in result.speakers:
            lines.append(
                f"• {s.speaker}: {s.percentage_speech}% do áudio ({s.total_speech_time:.1f}s, {s.turn_count} falas)"
            )
    else:
        lines.append("• Nenhum locutor registrado.")

    lines.extend([
        "",
        "TRANSCRIÇÃO E MINUTAGEM:",
        "-" * 80,
    ])

    if result.dialogue:
        for d in result.dialogue:
            lines.append(f"{d.timestamp_display} {d.speaker}:")
            lines.append(f"  {d.text}")
            lines.append("")
    elif result.raw_text:
        lines.append(result.raw_text)
        lines.append("")
    else:
        lines.append("Nenhuma fala identificada no áudio.")
        lines.append("")

    legal_notice_text = getattr(
        meta,
        "legal_notice",
        "Nos termos do art. 405, § 2º, do CPP, o registro fonográfico/audiovisual constitui a fonte primária do ato processual."
    )
    lines.extend([
        "-" * 80,
        "NOTA DE CONFORMIDADE LEGAL:",
        legal_notice_text,
        "-" * 80,
        "Fim do Relatório — Gerado automaticamente por Estagiaúdio.",
    ])

    content = "\n".join(lines) + "\n"
    target.write_text(content, encoding="utf-8")
    return target
