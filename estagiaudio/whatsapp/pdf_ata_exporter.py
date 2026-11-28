"""
estagiaudio.whatsapp.pdf_ata_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generates interleaved WhatsApp Ata PDF reports using ReportLab following the
exact visual standard of estagiaudio.export.pdf_exporter (A4, NumberedCanvas
'Página X de Y', #3B82F6 table headers, color-coded participants, and legal notice).
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Union

from estagiaudio.export.pdf_exporter import HAS_REPORTLAB, NumberedCanvas, _escape_xml
from estagiaudio.whatsapp.docx_ata_exporter import (
    _collect_participant_stats,
    _format_period,
)
from estagiaudio.whatsapp.parser import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT, extrair_nome_anexo

if HAS_REPORTLAB:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (
        HRFlowable,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    class _WhatsAppAtaCanvas(NumberedCanvas):
        """Two-pass canvas with WhatsApp Ata running header and 'Página X de Y' footer."""

        def draw_page_decorations(self, page_count: int):
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))

            if self._pageNumber > 1:
                self.drawString(54, 842 - 36, "ESTAGIAÚDIO — Ata de Conversa de WhatsApp")
                self.setStrokeColor(colors.HexColor("#CBD5E1"))
                self.setLineWidth(0.5)
                self.line(54, 842 - 42, 595 - 54, 842 - 42)

            footer_text = f"Página {self._pageNumber} de {page_count}"
            self.drawRightString(595 - 54, 36, footer_text)
            self.drawString(54, 36, "100% Offline — Gerado por Estagiaúdio")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 48, 595 - 54, 48)

            self.restoreState()


def _to_pdf_html(text: str) -> str:
    """Escapes XML entities and preserves line breaks for ReportLab Paragraphs."""
    return _escape_xml(text).replace("\r\n", "\n").replace("\n", "<br/>")


def export_ata_pdf(
    messages: List[Dict[str, str]],
    transcriptions_map: Dict[str, str],
    metadata: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """
    Exports an interleaved WhatsApp conversation (text + transcribed audios)
    to a styled .pdf document matching estagiaudio.export.pdf_exporter.
    """
    if not HAS_REPORTLAB:
        raise RuntimeError("reportlab não está instalado para gerar a Ata PDF.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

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
        "AtaTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#1E293B"),
        alignment=1,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AtaSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748B"),
        alignment=1,
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "AtaHeading2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=12,
        spaceAfter=6,
    )
    meta_label_style = ParagraphStyle(
        "AtaMetaLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )
    meta_val_style = ParagraphStyle(
        "AtaMetaVal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#0F172A"),
    )
    th_style = ParagraphStyle(
        "AtaTableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.white,
        alignment=1,
    )
    td_style = ParagraphStyle(
        "AtaTableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
    )
    ts_style = ParagraphStyle(
        "AtaMsgHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
    )
    body_style = ParagraphStyle(
        "AtaMsgBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        leftIndent=12,
        spaceAfter=6,
    )
    audio_body_style = ParagraphStyle(
        "AtaAudioBody",
        parent=body_style,
        fontName="Helvetica-Oblique",
    )
    muted_body_style = ParagraphStyle(
        "AtaMutedBody",
        parent=body_style,
        fontName="Helvetica-Oblique",
        fontSize=9,
        textColor=colors.HexColor("#64748B"),
    )
    legal_p_style = ParagraphStyle(
        "AtaLegalNotice",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#64748B"),
        leftIndent=8,
        spaceAfter=12,
    )

    story = []

    # Header
    story.append(Paragraph("ESTAGIAÚDIO — ATA DE CONVERSA DE WHATSAPP", title_style))
    story.append(
        Paragraph("Transcrição Cronológica Intercalada (Mensagens de Texto e Áudios)", subtitle_style)
    )
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E2E8F0"), spaceAfter=10))

    # 1. Metadata Table
    story.append(Paragraph("1. Metadados da Conversa", h2_style))
    generated_at = metadata.get(
        "generated_at",
        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    meta_rows = [
        [
            Paragraph("Origem dos Autos/Chat:", meta_label_style),
            Paragraph(_escape_xml(metadata.get("source_name", "Conversa WhatsApp")), meta_val_style),
        ],
        [
            Paragraph("Período da Conversa:", meta_label_style),
            Paragraph(_escape_xml(_format_period(messages)), meta_val_style),
        ],
        [
            Paragraph("Total de Mensagens Lidas:", meta_label_style),
            Paragraph(str(len(messages)), meta_val_style),
        ],
        [
            Paragraph("Áudios Transcritos:", meta_label_style),
            Paragraph(str(metadata.get("audio_count", len(transcriptions_map))), meta_val_style),
        ],
        [
            Paragraph("Motor de Transcrição:", meta_label_style),
            Paragraph(_escape_xml(metadata.get("engine_label", "faster-whisper (Offline)")), meta_val_style),
        ],
        [
            Paragraph("Data de Geração:", meta_label_style),
            Paragraph(_escape_xml(generated_at), meta_val_style),
        ],
    ]
    if metadata.get("source_sha256"):
        meta_rows.append([
            Paragraph("Hash SHA-256 (Origem):", meta_label_style),
            Paragraph(
                f'<font name="Courier" size="7.5">{_escape_xml(metadata["source_sha256"])}</font>',
                meta_val_style,
            ),
        ])

    t_meta = Table(meta_rows, colWidths=[140, 340])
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

    # 2. Participants Summary Table
    story.append(Paragraph("2. Resumo de Participantes", h2_style))
    participant_stats = _collect_participant_stats(messages)
    if participant_stats:
        spk_rows = [[
            Paragraph("Participante", th_style),
            Paragraph("Mensagens de Texto", th_style),
            Paragraph("Áudios Enviados", th_style),
            Paragraph("Total de Interações", th_style),
        ]]
        for participant, counts in participant_stats.items():
            spk_rows.append([
                Paragraph(_escape_xml(participant), td_style),
                Paragraph(str(counts["textos"]), td_style),
                Paragraph(str(counts["audios"]), td_style),
                Paragraph(str(counts["total"]), td_style),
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
        story.append(Paragraph("Nenhum participante identificado.", body_style))

    story.append(Spacer(1, 12))

    # 3. Interleaved Chronological Transcript
    story.append(Paragraph("3. Conversa Cronológica Intercalada", h2_style))

    palette_hex = ["#2563EB", "#D97706", "#10B981", "#8B5CF6", "#4F46E5"]
    speaker_color_map: Dict[str, str] = {
        name: palette_hex[idx % len(palette_hex)]
        for idx, name in enumerate(participant_stats.keys())
    }

    if messages:
        for msg in messages:
            sender = msg.get("sender", "Desconhecido")
            content = msg.get("content", "")
            filename = extrair_nome_anexo(content)
            ext = Path(filename).suffix.lower() if filename else ""

            esc_ts = _escape_xml(f"[{msg.get('date', '')} {msg.get('time', '')}]")
            esc_spk = _escape_xml(sender)
            spk_hex = "#64748B" if sender == "SISTEMA" else speaker_color_map.get(sender, "#4F46E5")

            header_html = f'<font color="#64748B"><b>{esc_ts}</b></font> <font color="{spk_hex}"><b>{esc_spk}</b></font>'
            if filename and ext in AUDIO_EXT:
                header_html += f' <font color="#64748B"><b>{_escape_xml(f"[ÁUDIO: {filename}]")}</b></font>'

            if filename:
                if ext in AUDIO_EXT:
                    transcript = transcriptions_map.get(
                        filename,
                        "[Arquivo de áudio não encontrado na pasta]",
                    )
                    body_plain = f'"{transcript}"'
                    p_body = Paragraph(_to_pdf_html(body_plain), audio_body_style)
                elif ext in IMAGE_EXT:
                    body_plain = f"[IMAGEM ANEXADA: {filename}]"
                    p_body = Paragraph(_escape_xml(body_plain), muted_body_style)
                elif ext in VIDEO_EXT:
                    body_plain = f"[VÍDEO ANEXADO: {filename}]"
                    p_body = Paragraph(_escape_xml(body_plain), muted_body_style)
                else:
                    body_plain = f"[DOCUMENTO ANEXADO: {filename}]"
                    p_body = Paragraph(_escape_xml(body_plain), muted_body_style)
            else:
                body_plain = content
                style_to_use = muted_body_style if sender == "SISTEMA" else body_style
                p_body = Paragraph(_to_pdf_html(body_plain), style_to_use)

            p_header = Paragraph(header_html, ts_style)
            if len(body_plain) < 1200:
                story.append(KeepTogether([p_header, p_body]))
            else:
                story.append(p_header)
                story.append(p_body)
    else:
        story.append(Paragraph("Nenhuma mensagem encontrada no arquivo de conversa.", body_style))

    story.append(Spacer(1, 12))

    # 4. Legal Compliance Section
    story.append(Paragraph("4. Nota de Conformidade Legal", h2_style))
    legal_notice = metadata.get(
        "legal_notice",
        "Os arquivos originais exportados do WhatsApp (texto e mídias de áudio) permanecem como fonte "
        "primária da prova digital, preservada a integridade do arquivo de origem via hash SHA-256 quando "
        "aplicável. A presente ata constitui transcrição cronológica consolidada para fins de consulta processual.",
    )
    story.append(Paragraph(_escape_xml(legal_notice), legal_p_style))

    doc.build(story, canvasmaker=_WhatsAppAtaCanvas)
    return target
