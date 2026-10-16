"""
estagiaudio.export.pdf_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
PDF document exporter for Estagiaúdio transcription results.
Generates styled PDF documents with headers, speaker statistics,
minutagem dialogue blocks, and 'Página X de Y' pagination via ReportLab NumberedCanvas.
"""

import html
from pathlib import Path
from typing import Union
from estagiaudio.models import TranscriptionResult

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        KeepTogether,
        HRFlowable,
    )
    from reportlab.pdfgen import canvas
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def _escape_xml(text: str) -> str:
    """
    Escapes XML entities (&, <, >, ", ') for safe ReportLab Platypus Paragraph parsing.
    """
    if not text:
        return ""
    return html.escape(str(text), quote=True)



if HAS_REPORTLAB:
    class NumberedCanvas(canvas.Canvas):
        """
        Two-pass canvas for dynamic total page count ('Página X de Y') and running headers.
        """
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            num_pages = len(self._saved_page_states)
            if num_pages == 0:
                self._saved_page_states.append(dict(self.__dict__))
                num_pages = 1
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self.draw_page_decorations(num_pages)
                super().showPage()
            super().save()

        def draw_page_decorations(self, page_count: int):
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))

            # Running Header (pages > 1)
            if self._pageNumber > 1:
                self.drawString(54, 842 - 36, "ESTAGIAÚDIO — Relatório de Transcrição e Minutagem")
                self.setStrokeColor(colors.HexColor("#CBD5E1"))
                self.setLineWidth(0.5)
                self.line(54, 842 - 42, 595 - 54, 842 - 42)

            # Running Footer
            footer_text = f"Página {self._pageNumber} de {page_count}"
            self.drawRightString(595 - 54, 36, footer_text)
            self.drawString(54, 36, "100% Offline — Gerado por Estagiaúdio")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 48, 595 - 54, 48)

            self.restoreState()


def export_pdf(result: TranscriptionResult, output_path: Union[str, Path]) -> Path:
    """
    Exports a TranscriptionResult to a styled PDF document using ReportLab.

    Args:
        result: TranscriptionResult instance.
        output_path: Target path for the .pdf file.

    Returns:
        Path to the generated .pdf file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if HAS_REPORTLAB:
        doc = SimpleDocTemplate(
            str(target),
            pagesize=A4,
            leftMargin=54,
            rightMargin=54,
            topMargin=54,
            bottomMargin=54,
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#1E293B"),
            alignment=1,  # Center
            spaceAfter=4,
        )

        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#64748B"),
            alignment=1,  # Center
            spaceAfter=14,
        )

        h2_style = ParagraphStyle(
            "Heading2Custom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1E293B"),
            spaceBefore=12,
            spaceAfter=6,
        )

        meta_label_style = ParagraphStyle(
            "MetaLabel",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#475569"),
        )

        meta_val_style = ParagraphStyle(
            "MetaVal",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#0F172A"),
        )

        th_style = ParagraphStyle(
            "TableHeader",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.white,
            alignment=1,
        )

        td_style = ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#0F172A"),
            alignment=0,
        )

        ts_style = ParagraphStyle(
            "DialogueTimestamp",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#475569"),
        )

        body_style = ParagraphStyle(
            "DialogueBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#1E293B"),
            leftIndent=12,
            spaceAfter=6,
        )

        story = []

        # Title
        story.append(Paragraph("ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO", title_style))
        story.append(Paragraph("Identificação de Locutores &amp; Minutagem Precisa", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E2E8F0"), spaceAfter=10))

        # 1. Metadata
        story.append(Paragraph("1. Metadados do Arquivo", h2_style))
        meta = result.metadata
        meta_data = [
            [
                Paragraph("Arquivo de Origem:", meta_label_style),
                Paragraph(_escape_xml(meta.filename), meta_val_style),
            ],
            [
                Paragraph("Duração Total:", meta_label_style),
                Paragraph(_escape_xml(f"{meta.formatted_duration} ({meta.duration_seconds:.1f}s)"), meta_val_style),
            ],
            [
                Paragraph("Modelo &amp; Idioma:", meta_label_style),
                Paragraph(_escape_xml(f"{meta.model_size} | {meta.language.upper()}"), meta_val_style),
            ],
            [
                Paragraph("Data da Transcrição:", meta_label_style),
                Paragraph(_escape_xml(meta.transcribed_at), meta_val_style),
            ],
        ]
        if getattr(meta, "source_sha256", None):
            meta_data.append([
                Paragraph("Hash SHA-256:", meta_label_style),
                Paragraph(f'<font name="Courier" size="7.5">{_escape_xml(meta.source_sha256)}</font>', meta_val_style),
            ])

        t_meta = Table(meta_data, colWidths=[130, 350])
        t_meta.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )
        story.append(t_meta)
        story.append(Spacer(1, 10))

        # 2. Speaker Summary Table
        story.append(Paragraph("2. Resumo de Locutores", h2_style))
        if result.speakers:
            spk_rows = [[
                Paragraph("Locutor", th_style),
                Paragraph("Intervenções", th_style),
                Paragraph("Tempo Total", th_style),
                Paragraph("Participação", th_style),
            ]]
            for spk in result.speakers:
                spk_rows.append([
                    Paragraph(_escape_xml(spk.speaker), td_style),
                    Paragraph(str(spk.turn_count), td_style),
                    Paragraph(f"{spk.total_speech_time:.1f}s", td_style),
                    Paragraph(f"{spk.percentage_speech:.1f}%", td_style),
                ])
            t_spk = Table(spk_rows, colWidths=[180, 100, 100, 100])
            t_spk.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3B82F6")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ])
            )
            story.append(t_spk)
        else:
            story.append(Paragraph("Nenhum locutor registrado.", body_style))

        story.append(Spacer(1, 12))

        # 3. Transcript
        story.append(Paragraph("3. Transcrição com Minutagem", h2_style))
        if result.dialogue:
            speaker_colors = {
                "Locutor 1": "#2563EB",
                "Locutor 2": "#D97706",
                "Locutor 3": "#10B981",
                "Locutor 4": "#8B5CF6",
            }
            for d in result.dialogue:
                color_hex = speaker_colors.get(d.speaker, "#4F46E5")
                esc_ts = _escape_xml(d.timestamp_display)
                esc_spk = _escape_xml(d.speaker)
                esc_text = _escape_xml(d.text)
                header_html = f'<font color="#64748B"><b>{esc_ts}</b></font> <font color="{color_hex}"><b>{esc_spk}</b></font>'
                story.append(KeepTogether([
                    Paragraph(header_html, ts_style),
                    Paragraph(esc_text, body_style),
                ]))
        elif result.raw_text:
            story.append(Paragraph(_escape_xml(result.raw_text), body_style))
        else:
            story.append(Paragraph("Nenhuma fala identificada no áudio.", body_style))

        story.append(Spacer(1, 12))

        # 4. Legal Compliance Section
        story.append(Paragraph("4. Nota de Conformidade Legal", h2_style))
        legal_notice_text = getattr(
            result.metadata,
            "legal_notice",
            "Nos termos do art. 405, § 2º, do CPP, o registro audiovisual constitui a fonte primária do ato processual. A presente transcrição serve como índice de consulta."
        )
        legal_p_style = ParagraphStyle(
            "LegalNoticeStyle",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#64748B"),
            leftIndent=8,
            spaceAfter=12,
        )
        story.append(Paragraph(_escape_xml(legal_notice_text), legal_p_style))

        doc.build(story, canvasmaker=NumberedCanvas)
    else:
        # Fallback minimal valid PDF binary
        lines = [
            "%PDF-1.4",
            "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
            "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
            "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj",
            "4 0 obj << /Length 120 >> stream",
            "BT /F1 12 Tf 50 800 Td (ESTAGIAUDIO - RELATORIO DE TRANSCRICAO) Tj ET",
            "endstream endobj",
            "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
            "xref",
            "0 6",
            "0000000000 65535 f ",
            "0000000010 00000 n ",
            "0000000060 00000 n ",
            "0000000117 00000 n ",
            "0000000248 00000 n ",
            "0000000418 00000 n ",
            "trailer << /Size 6 /Root 1 0 R >>",
            "startxref",
            "495",
            "%%EOF",
        ]
        target.write_bytes("\n".join(lines).encode("latin-1"))

    return target
