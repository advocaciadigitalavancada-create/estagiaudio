"""
estagiaudio.export.docx_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
DOCX document exporter for Estagiaúdio transcription results.
Generates styled Word documents with metadata tables, speaker statistics,
and timestamped dialogue blocks.
"""

import html
from pathlib import Path
from typing import Union
import zipfile
from estagiaudio.models import TranscriptionResult

try:
    import docx
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn
    HAS_PYTHON_DOCX = True
except ImportError:
    HAS_PYTHON_DOCX = False


def _set_cell_background(cell, fill_hex: str):
    """Sets table cell background color."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Sets internal cell margins in twips."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def export_docx(result: TranscriptionResult, output_path: Union[str, Path]) -> Path:
    """
    Exports a TranscriptionResult to a formatted .docx Microsoft Word document.

    Args:
        result: TranscriptionResult instance.
        output_path: Target path for the .docx file.

    Returns:
        Path to the generated .docx file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if HAS_PYTHON_DOCX:
        doc = docx.Document()

        # Page Setup (1 inch / 25.4mm margins)
        sections = doc.sections
        for section in sections:
            section.top_margin = Inches(1.0)
            section.bottom_margin = Inches(1.0)
            section.left_margin = Inches(1.0)
            section.right_margin = Inches(1.0)

        # Document Title
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title_p.add_run("ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO")
        title_run.font.name = "Segoe UI"
        title_run.font.size = Pt(18)
        title_run.font.bold = True
        title_run.font.color.rgb = RGBColor(30, 41, 59)

        subtitle_p = doc.add_paragraph()
        subtitle_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_run = subtitle_p.add_run("Transcrição e Identificação de Locutores com Minutagem")
        sub_run.font.name = "Segoe UI"
        sub_run.font.size = Pt(11)
        sub_run.font.italic = True
        sub_run.font.color.rgb = RGBColor(100, 116, 139)

        doc.add_paragraph()

        # 1. Metadata Table
        meta_heading = doc.add_heading("1. Metadados do Arquivo", level=2)
        meta_heading.runs[0].font.name = "Segoe UI"
        meta_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

        meta = result.metadata
        meta_rows = [
            ("Arquivo de Origem:", meta.filename),
            ("Duração Total:", f"{meta.formatted_duration} ({meta.duration_seconds:.1f} segundos)"),
            ("Modelo Utilizado:", f"faster-whisper ({meta.model_size}) | Idioma: {meta.language.upper()}"),
            ("Data da Transcrição:", meta.transcribed_at),
        ]
        if getattr(meta, "source_sha256", None):
            meta_rows.append(("Hash SHA-256 (Origem):", meta.source_sha256))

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

        # 2. Speaker Summary Table
        spk_heading = doc.add_heading("2. Resumo de Locutores", level=2)
        spk_heading.runs[0].font.name = "Segoe UI"
        spk_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

        if result.speakers:
            table_spk = doc.add_table(rows=len(result.speakers) + 1, cols=4)
            table_spk.alignment = WD_TABLE_ALIGNMENT.CENTER
            table_spk.autofit = False

            headers = ["Locutor", "Intervenções (Falas)", "Tempo Total (s)", "Participação (%)"]
            col_widths = [Inches(2.5), Inches(1.5), Inches(1.3), Inches(1.2)]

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

            for i, spk in enumerate(result.speakers):
                row_cells = table_spk.rows[i + 1].cells
                row_data = [
                    spk.speaker,
                    str(spk.turn_count),
                    f"{spk.total_speech_time:.1f}s",
                    f"{spk.percentage_speech:.1f}%",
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
            p_none = doc.add_paragraph("Nenhum locutor identificado.")
            p_none.runs[0].font.name = "Segoe UI"

        doc.add_paragraph()

        # 3. Transcript & Minutagem
        trans_heading = doc.add_heading("3. Transcrição com Minutagem", level=2)
        trans_heading.runs[0].font.name = "Segoe UI"
        trans_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

        if result.dialogue:
            speaker_colors = {
                "Locutor 1": RGBColor(37, 99, 235),   # Blue
                "Locutor 2": RGBColor(217, 119, 6),   # Amber
                "Locutor 3": RGBColor(16, 185, 129),  # Emerald
                "Locutor 4": RGBColor(139, 92, 246),  # Purple
            }
            default_color = RGBColor(79, 70, 229)

            for d in result.dialogue:
                p_header = doc.add_paragraph()
                p_header.paragraph_format.space_before = Pt(8)
                p_header.paragraph_format.space_after = Pt(2)

                # Timestamp badge
                r_ts = p_header.add_run(f"{d.timestamp_display} ")
                r_ts.font.name = "Segoe UI"
                r_ts.font.size = Pt(9.5)
                r_ts.font.bold = True
                r_ts.font.color.rgb = RGBColor(100, 116, 139)

                # Speaker name
                r_spk = p_header.add_run(f"{d.speaker}")
                r_spk.font.name = "Segoe UI"
                r_spk.font.size = Pt(10.5)
                r_spk.font.bold = True
                r_spk.font.color.rgb = speaker_colors.get(d.speaker, default_color)

                # Spoken text
                p_text = doc.add_paragraph()
                p_text.paragraph_format.left_indent = Inches(0.25)
                p_text.paragraph_format.space_before = Pt(0)
                p_text.paragraph_format.space_after = Pt(6)
                r_text = p_text.add_run(d.text)
                r_text.font.name = "Segoe UI"
                r_text.font.size = Pt(10.5)
                r_text.font.color.rgb = RGBColor(30, 41, 59)
        elif result.raw_text:
            p_raw = doc.add_paragraph(result.raw_text)
            p_raw.runs[0].font.name = "Segoe UI"
        else:
            p_empty = doc.add_paragraph("Nenhuma fala identificada no áudio.")
            p_empty.runs[0].font.name = "Segoe UI"

        # 4. Legal Compliance Section
        doc.add_paragraph()
        legal_heading = doc.add_heading("4. Nota de Conformidade Legal", level=2)
        legal_heading.runs[0].font.name = "Segoe UI"
        legal_heading.runs[0].font.color.rgb = RGBColor(30, 41, 59)

        legal_notice_text = getattr(
            result.metadata,
            "legal_notice",
            "Nos termos do art. 405, § 2º, do CPP, o registro audiovisual constitui a fonte primária do ato processual. A presente transcrição serve como índice de consulta."
        )
        p_legal = doc.add_paragraph()
        p_legal.paragraph_format.left_indent = Inches(0.2)
        r_legal = p_legal.add_run(legal_notice_text)
        r_legal.font.name = "Segoe UI"
        r_legal.font.size = Pt(9.0)
        r_legal.font.italic = True
        r_legal.font.color.rgb = RGBColor(100, 116, 139)

        # Footer
        doc.add_paragraph()
        p_foot = doc.add_paragraph("Fim do Relatório — Gerado automaticamente por Estagiaúdio.")
        p_foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_foot = p_foot.runs[0]
        r_foot.font.name = "Segoe UI"
        r_foot.font.size = Pt(8.5)
        r_foot.font.italic = True
        r_foot.font.color.rgb = RGBColor(148, 163, 184)

        doc.save(str(target))
    else:
        # Fallback: Create minimal valid OpenXML docx zip package
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
            '  <Default Extension="xml" ContentType="application/xml"/>\n'
            '  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>\n'
            '</Types>'
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>\n'
            '</Relationships>'
        )
        esc_filename = html.escape(str(result.metadata.filename), quote=True)
        body_xml = f'<w:p><w:r><w:t>ESTAGIAÚDIO — {esc_filename}</w:t></w:r></w:p>'
        for d in result.dialogue:
            esc_ts = html.escape(str(d.timestamp_display), quote=True)
            esc_spk = html.escape(str(d.speaker), quote=True)
            esc_text = html.escape(str(d.text), quote=True)
            body_xml += f'<w:p><w:r><w:t>{esc_ts} {esc_spk}: {esc_text}</w:t></w:r></w:p>'

        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
            f'  <w:body>{body_xml}</w:body>\n'
            '</w:document>'
        )

        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("word/document.xml", doc_xml)

    return target
