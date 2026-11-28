"""
estagiaudio.whatsapp.docx_ata_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generates interleaved WhatsApp Ata DOCX reports following the exact visual
standard of estagiaudio.export.docx_exporter (Segoe UI, #3B82F6 table headers,
zebra shading, color-coded participants, metadata & legal compliance sections).
"""

from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from estagiaudio.export.docx_exporter import (
    HAS_PYTHON_DOCX,
    _set_cell_background,
    _set_cell_margins,
)
from estagiaudio.whatsapp.parser import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT, extrair_nome_anexo

if HAS_PYTHON_DOCX:
    import docx
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor


def _format_period(messages: List[Dict[str, str]]) -> str:
    """Returns formatted start-to-end date range from parsed messages."""
    valid = [m for m in messages if m.get("date") and m.get("time")]
    if not valid:
        return "Não identificado"
    first = valid[0]
    last = valid[-1]
    if first["date"] == last["date"]:
        return f"{first['date']} ({first['time']} a {last['time']})"
    return f"{first['date']} {first['time']} até {last['date']} {last['time']}"


def _collect_participant_stats(
    messages: List[Dict[str, str]],
) -> "OrderedDict[str, Dict[str, int]]":
    """Counts text/other messages and audio messages per participant (excluding SISTEMA)."""
    stats: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
    for msg in messages:
        sender = msg.get("sender", "Desconhecido")
        if sender == "SISTEMA":
            continue
        if sender not in stats:
            stats[sender] = {"textos": 0, "audios": 0, "total": 0}
        attach = extrair_nome_anexo(msg.get("content", ""))
        is_audio = bool(attach and Path(attach).suffix.lower() in AUDIO_EXT)
        if is_audio:
            stats[sender]["audios"] += 1
        else:
            stats[sender]["textos"] += 1
        stats[sender]["total"] += 1
    return stats


def export_ata_docx(
    messages: List[Dict[str, str]],
    transcriptions_map: Dict[str, str],
    metadata: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """
    Exports an interleaved WhatsApp conversation (text + transcribed audios)
    to a styled .docx document matching estagiaudio.export.docx_exporter.
    """
    if not HAS_PYTHON_DOCX:
        raise RuntimeError("python-docx não está instalado para gerar a Ata DOCX.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = docx.Document()

    # Page Setup (1 inch / 25.4mm margins — identical to docx_exporter)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Document Title
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run("ESTAGIAÚDIO — ATA DE CONVERSA DE WHATSAPP")
    title_run.font.name = "Segoe UI"
    title_run.font.size = Pt(18)
    title_run.font.bold = True
    title_run.font.color.rgb = RGBColor(30, 41, 59)

    subtitle_p = doc.add_paragraph()
    subtitle_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle_p.add_run("Transcrição Cronológica Intercalada (Mensagens de Texto e Áudios)")
    sub_run.font.name = "Segoe UI"
    sub_run.font.size = Pt(11)
    sub_run.font.italic = True
    sub_run.font.color.rgb = RGBColor(100, 116, 139)

    doc.add_paragraph()

    # 1. Metadata Table
    meta_heading = doc.add_heading("1. Metadados da Conversa", level=2)
    meta_heading.runs[0].font.name = "Segoe UI"
    meta_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

    generated_at = metadata.get(
        "generated_at",
        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    meta_rows = [
        ("Origem dos Autos/Chat:", metadata.get("source_name", "Conversa WhatsApp")),
        ("Período da Conversa:", _format_period(messages)),
        ("Total de Mensagens Lidas:", str(len(messages))),
        ("Áudios Transcritos:", str(metadata.get("audio_count", len(transcriptions_map)))),
        ("Motor de Transcrição:", metadata.get("engine_label", "faster-whisper (Offline)")),
        ("Data de Geração:", generated_at),
    ]
    if metadata.get("source_sha256"):
        meta_rows.append(("Hash SHA-256 (Origem):", str(metadata["source_sha256"])))

    table_meta = doc.add_table(rows=len(meta_rows), cols=2)
    table_meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_meta.autofit = False

    for i, (label, val) in enumerate(meta_rows):
        cell_lbl = table_meta.rows[i].cells[0]
        cell_val = table_meta.rows[i].cells[1]
        cell_lbl.width = Inches(2.2)
        cell_val.width = Inches(4.3)

        p_lbl = cell_lbl.paragraphs[0]
        r_lbl = p_lbl.add_run(label)
        r_lbl.font.name = "Segoe UI"
        r_lbl.font.size = Pt(9.5 if "SHA-256" in label else 10)
        r_lbl.font.bold = True
        r_lbl.font.color.rgb = RGBColor(71, 85, 105)

        p_val = cell_val.paragraphs[0]
        r_val = p_val.add_run(str(val))
        r_val.font.name = "Consolas" if "SHA-256" in label else "Segoe UI"
        r_val.font.size = Pt(8.5 if "SHA-256" in label else 10)
        r_val.font.color.rgb = RGBColor(15, 23, 42)

        _set_cell_margins(cell_lbl, top=60, bottom=60, left=100, right=100)
        _set_cell_margins(cell_val, top=60, bottom=60, left=100, right=100)
        if i % 2 == 0:
            _set_cell_background(cell_lbl, "F8FAFC")
            _set_cell_background(cell_val, "F8FAFC")

    doc.add_paragraph()

    # 2. Participants Summary Table
    spk_heading = doc.add_heading("2. Resumo de Participantes", level=2)
    spk_heading.runs[0].font.name = "Segoe UI"
    spk_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

    participant_stats = _collect_participant_stats(messages)
    if participant_stats:
        table_spk = doc.add_table(rows=len(participant_stats) + 1, cols=4)
        table_spk.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_spk.autofit = False

        headers = ["Participante", "Mensagens de Texto", "Áudios Enviados", "Total de Interações"]
        col_widths = [Inches(2.5), Inches(1.4), Inches(1.3), Inches(1.3)]

        for j, h in enumerate(headers):
            cell = table_spk.rows[0].cells[j]
            cell.width = col_widths[j]
            p = cell.paragraphs[0]
            run = p.add_run(h)
            run.font.name = "Segoe UI"
            run.font.size = Pt(10)
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            _set_cell_background(cell, "3B82F6")
            _set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

        for i, (participant, counts) in enumerate(participant_stats.items()):
            row_cells = table_spk.rows[i + 1].cells
            row_data = [
                participant,
                str(counts["textos"]),
                str(counts["audios"]),
                str(counts["total"]),
            ]
            for j, val in enumerate(row_data):
                cell = row_cells[j]
                cell.width = col_widths[j]
                p = cell.paragraphs[0]
                run = p.add_run(val)
                run.font.name = "Segoe UI"
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(15, 23, 42)
                _set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
                if i % 2 == 1:
                    _set_cell_background(cell, "F1F5F9")
    else:
        p_none = doc.add_paragraph("Nenhum participante identificado.")
        p_none.runs[0].font.name = "Segoe UI"

    doc.add_paragraph()

    # 3. Interleaved Chronological Transcript
    trans_heading = doc.add_heading("3. Conversa Cronológica Intercalada", level=2)
    trans_heading.runs[0].font.name = "Segoe UI"
    trans_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

    palette = [
        RGBColor(37, 99, 235),   # Blue
        RGBColor(217, 119, 6),   # Amber
        RGBColor(16, 185, 129),  # Emerald
        RGBColor(139, 92, 246),  # Purple
        RGBColor(79, 70, 229),   # Indigo
    ]
    speaker_color_map: Dict[str, RGBColor] = {
        name: palette[idx % len(palette)]
        for idx, name in enumerate(participant_stats.keys())
    }
    system_color = RGBColor(100, 116, 139)

    if messages:
        for msg in messages:
            sender = msg.get("sender", "Desconhecido")
            content = msg.get("content", "")
            filename = extrair_nome_anexo(content)
            ext = Path(filename).suffix.lower() if filename else ""

            p_header = doc.add_paragraph()
            p_header.paragraph_format.space_before = Pt(8)
            p_header.paragraph_format.space_after = Pt(2)

            r_ts = p_header.add_run(f"[{msg.get('date', '')} {msg.get('time', '')}] ")
            r_ts.font.name = "Segoe UI"
            r_ts.font.size = Pt(9.5)
            r_ts.font.bold = True
            r_ts.font.color.rgb = RGBColor(100, 116, 139)

            r_spk = p_header.add_run(sender)
            r_spk.font.name = "Segoe UI"
            r_spk.font.size = Pt(10.5)
            r_spk.font.bold = True
            r_spk.font.color.rgb = (
                system_color if sender == "SISTEMA" else speaker_color_map.get(sender, RGBColor(79, 70, 229))
            )

            if filename and ext in AUDIO_EXT:
                r_tag = p_header.add_run(f" [ÁUDIO: {filename}]")
                r_tag.font.name = "Segoe UI"
                r_tag.font.size = Pt(9.0)
                r_tag.font.bold = True
                r_tag.font.color.rgb = RGBColor(100, 116, 139)

            p_body = doc.add_paragraph()
            p_body.paragraph_format.left_indent = Inches(0.25)
            p_body.paragraph_format.space_before = Pt(0)
            p_body.paragraph_format.space_after = Pt(6)

            if filename:
                if ext in AUDIO_EXT:
                    transcript = transcriptions_map.get(
                        filename,
                        "[Arquivo de áudio não encontrado na pasta]",
                    )
                    r_body = p_body.add_run(f'"{transcript}"')
                    r_body.font.name = "Segoe UI"
                    r_body.font.size = Pt(10.5)
                    r_body.font.italic = True
                    r_body.font.color.rgb = RGBColor(30, 41, 59)
                elif ext in IMAGE_EXT:
                    r_body = p_body.add_run(f"[IMAGEM ANEXADA: {filename}]")
                    r_body.font.name = "Segoe UI"
                    r_body.font.size = Pt(9.5)
                    r_body.font.italic = True
                    r_body.font.color.rgb = RGBColor(100, 116, 139)
                elif ext in VIDEO_EXT:
                    r_body = p_body.add_run(f"[VÍDEO ANEXADO: {filename}]")
                    r_body.font.name = "Segoe UI"
                    r_body.font.size = Pt(9.5)
                    r_body.font.italic = True
                    r_body.font.color.rgb = RGBColor(100, 116, 139)
                else:
                    r_body = p_body.add_run(f"[DOCUMENTO ANEXADO: {filename}]")
                    r_body.font.name = "Segoe UI"
                    r_body.font.size = Pt(9.5)
                    r_body.font.italic = True
                    r_body.font.color.rgb = RGBColor(100, 116, 139)
            else:
                r_body = p_body.add_run(content)
                r_body.font.name = "Segoe UI"
                r_body.font.size = Pt(10.5)
                r_body.font.color.rgb = (
                    RGBColor(100, 116, 139) if sender == "SISTEMA" else RGBColor(30, 41, 59)
                )
    else:
        p_empty = doc.add_paragraph("Nenhuma mensagem encontrada no arquivo de conversa.")
        p_empty.runs[0].font.name = "Segoe UI"

    # 4. Legal Compliance Section
    doc.add_paragraph()
    legal_heading = doc.add_heading("4. Nota de Conformidade Legal", level=2)
    legal_heading.runs[0].font.name = "Segoe UI"
    legal_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

    legal_notice = metadata.get(
        "legal_notice",
        "Os arquivos originais exportados do WhatsApp (texto e mídias de áudio) permanecem como fonte "
        "primária da prova digital, preservada a integridade do arquivo de origem via hash SHA-256 quando "
        "aplicável. A presente ata constitui transcrição cronológica consolidada para fins de consulta processual.",
    )
    p_legal = doc.add_paragraph()
    p_legal.paragraph_format.left_indent = Inches(0.2)
    r_legal = p_legal.add_run(legal_notice)
    r_legal.font.name = "Segoe UI"
    r_legal.font.size = Pt(9.0)
    r_legal.font.italic = True
    r_legal.font.color.rgb = RGBColor(100, 116, 139)

    # Footer
    doc.add_paragraph()
    p_foot = doc.add_paragraph("Fim da Ata — Gerado automaticamente por Estagiaúdio.")
    p_foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_foot = p_foot.runs[0]
    r_foot.font.name = "Segoe UI"
    r_foot.font.size = Pt(8.5)
    r_foot.font.italic = True
    r_foot.font.color.rgb = RGBColor(148, 163, 184)

    doc.save(str(target))
    return target
