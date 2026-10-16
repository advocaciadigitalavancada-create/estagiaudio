"""
tests.unit.test_export
~~~~~~~~~~~~~~~~~~~~~~
Unit test suite for Estagiaúdio document exporters:
- DOCX (python-docx)
- PDF (ReportLab Platypus with NumberedCanvas)
- TXT (UTF-8 plain text with minutagem)
- JSON (strict technical schema)
"""

import json
from pathlib import Path
import pytest
from docx import Document

from estagiaudio.export import (
    export_docx,
    export_json,
    export_pdf,
    export_txt,
)
from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)


@pytest.fixture
def rich_transcription_result() -> TranscriptionResult:
    """Fixture providing a realistic multi-turn, multi-speaker TranscriptionResult."""
    words_1 = [
        WordTimestamp(word="Olá,", original="Olá,", start=0.0, end=0.8, probability=0.99),
        WordTimestamp(word="bom", original="bom", start=0.9, end=1.2, probability=0.98),
        WordTimestamp(word="dia!", original="dia!", start=1.3, end=1.9, probability=0.97),
    ]
    words_2 = [
        WordTimestamp(word="Bom", original="Bom", start=2.2, end=2.5, probability=0.99),
        WordTimestamp(word="dia,", original="dia,", start=2.6, end=2.9, probability=0.98),
        WordTimestamp(word="Dr.", original="Dr.", start=3.0, end=3.3, probability=0.95),
        WordTimestamp(word="Carlos.", original="Carlos.", start=3.4, end=4.0, probability=0.96),
    ]
    words_3 = [
        WordTimestamp(word="Vamos", original="Vamos", start=4.5, end=5.0, probability=0.99),
        WordTimestamp(word="iniciar", original="iniciar", start=5.1, end=5.6, probability=0.98),
        WordTimestamp(word="a", original="a", start=5.7, end=5.8, probability=0.99),
        WordTimestamp(word="audiência.", original="audiência.", start=5.9, end=6.8, probability=0.97),
    ]

    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=1.9,
            timestamp_display="[00:00:00 - 00:00:01]",
            text="Olá, bom dia!",
            words=words_1,
        ),
        DialogueBlock(
            speaker="Locutor 2",
            start=2.2,
            end=4.0,
            timestamp_display="[00:00:02 - 00:00:04]",
            text="Bom dia, Dr. Carlos.",
            words=words_2,
        ),
        DialogueBlock(
            speaker="Locutor 1",
            start=4.5,
            end=6.8,
            timestamp_display="[00:00:04 - 00:00:06]",
            text="Vamos iniciar a audiência.",
            words=words_3,
        ),
    ]

    speakers = [
        SpeakerStats(speaker="Locutor 1", turn_count=2, total_speech_time=4.2, percentage_speech=70.0),
        SpeakerStats(speaker="Locutor 2", turn_count=1, total_speech_time=1.8, percentage_speech=30.0),
    ]

    metadata = TranscriptionMetadata(
        filename="audiencia_001.mp4",
        duration_seconds=7.0,
        formatted_duration="00:00:07",
        language="pt",
        model_size="base",
        speakers_detected=2,
        transcribed_at="2026-08-17T12:00:00Z",
    )

    return TranscriptionResult(
        job_id="job-rich-test-1234",
        metadata=metadata,
        speakers=speakers,
        dialogue=dialogue,
        words=words_1 + words_2 + words_3,
        raw_text="Olá, bom dia! Bom dia, Dr. Carlos. Vamos iniciar a audiência.",
    )


@pytest.fixture
def empty_transcription_result() -> TranscriptionResult:
    """Fixture providing an empty transcription result (silence/no speech)."""
    metadata = TranscriptionMetadata(
        filename="silencio.wav",
        duration_seconds=10.0,
        formatted_duration="00:00:10",
        language="pt",
        model_size="tiny",
        speakers_detected=0,
        transcribed_at="2026-08-17T12:00:00Z",
    )
    return TranscriptionResult(
        job_id="job-empty-silent",
        metadata=metadata,
        speakers=[],
        dialogue=[],
        words=[],
        raw_text="",
    )


class TestDocxExporter:
    """Test suite for DOCX export functionality."""

    def test_export_docx_standard_success(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "output.docx"
        result_path = export_docx(rich_transcription_result, out_file)

        assert isinstance(result_path, Path)
        assert result_path == out_file.resolve()
        assert out_file.exists()
        assert out_file.stat().st_size > 0

        # Validate with python-docx
        doc = Document(str(out_file))
        paragraphs_text = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n".join(paragraphs_text)

        assert "ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO" in full_text
        assert "1. Metadados do Arquivo" in full_text
        assert "2. Resumo de Locutores" in full_text
        assert "3. Transcrição com Minutagem" in full_text
        assert "[00:00:00 - 00:00:01] Locutor 1" in full_text
        assert "Olá, bom dia!" in full_text
        assert "[00:00:02 - 00:00:04] Locutor 2" in full_text
        assert "Bom dia, Dr. Carlos." in full_text
        assert "[00:00:04 - 00:00:06] Locutor 1" in full_text
        assert "Vamos iniciar a audiência." in full_text

        # Validate tables
        assert len(doc.tables) >= 2
        # Metadata table
        meta_tbl = doc.tables[0]
        assert len(meta_tbl.rows) == 4
        assert meta_tbl.rows[0].cells[0].text == "Arquivo de Origem:"
        assert meta_tbl.rows[0].cells[1].text == "audiencia_001.mp4"

        # Speaker table
        spk_tbl = doc.tables[1]
        assert len(spk_tbl.rows) == 3  # Header + 2 speakers
        assert spk_tbl.rows[0].cells[0].text == "Locutor"
        assert spk_tbl.rows[1].cells[0].text == "Locutor 1"
        assert spk_tbl.rows[2].cells[0].text == "Locutor 2"

    def test_export_docx_empty_dialogue(self, empty_transcription_result, tmp_path: Path):
        out_file = tmp_path / "empty.docx"
        export_docx(empty_transcription_result, out_file)

        assert out_file.exists()
        doc = Document(str(out_file))
        full_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Nenhuma fala identificada no áudio." in full_text

    def test_export_docx_nested_directory_creation(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "nested" / "sub" / "folder" / "relatorio.docx"
        export_docx(rich_transcription_result, str(out_file))
        assert out_file.exists()
        assert out_file.parent.is_dir()

    def test_export_docx_special_characters_and_accents(self, tmp_path: Path):
        special_dialogue = [
            DialogueBlock(
                speaker="Dra. Cláudia & Equipe <Jurídico>",
                start=0.0,
                end=3.0,
                timestamp_display="[00:00:00 - 00:00:03]",
                text="Ação rescisória no valor de R$ 1.500.000,00 — Aprovado com louvor! ⚖️🎙️",
                words=[],
            )
        ]
        meta = TranscriptionMetadata(
            filename="gravação_especial_&_<teste>.mp3",
            duration_seconds=3.0,
            formatted_duration="00:00:03",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-spec",
            metadata=meta,
            speakers=[
                SpeakerStats(
                    speaker="Dra. Cláudia & Equipe <Jurídico>",
                    turn_count=1,
                    total_speech_time=3.0,
                    percentage_speech=100.0,
                )
            ],
            dialogue=special_dialogue,
            words=[],
            raw_text="Ação rescisória",
        )
        out_file = tmp_path / "special.docx"
        export_docx(res, out_file)

        doc = Document(str(out_file))
        full_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Dra. Cláudia & Equipe <Jurídico>" in full_text
        assert "R$ 1.500.000,00" in full_text


class TestPdfExporter:
    """Test suite for PDF export functionality."""

    def test_export_pdf_standard_success(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "output.pdf"
        result_path = export_pdf(rich_transcription_result, out_file)

        assert isinstance(result_path, Path)
        assert result_path == out_file.resolve()
        assert out_file.exists()
        raw_bytes = out_file.read_bytes()
        assert raw_bytes.startswith(b"%PDF-")
        assert len(raw_bytes) > 500

    def test_export_pdf_empty_dialogue(self, empty_transcription_result, tmp_path: Path):
        out_file = tmp_path / "empty.pdf"
        export_pdf(empty_transcription_result, out_file)

        assert out_file.exists()
        assert out_file.read_bytes().startswith(b"%PDF-")

    def test_export_pdf_nested_directory_creation(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "deep" / "docs" / "export.pdf"
        export_pdf(rich_transcription_result, str(out_file))
        assert out_file.exists()
        assert out_file.parent.is_dir()

    def test_export_pdf_long_multipage_and_numbered_canvas(self, tmp_path: Path):
        """Generates enough dialogue turns to span across multiple PDF pages."""
        many_blocks = []
        for i in range(40):
            s = float(i * 30)
            e = float((i + 1) * 30)
            spk = f"Locutor {i % 3 + 1}"
            many_blocks.append(
                DialogueBlock(
                    speaker=spk,
                    start=s,
                    end=e,
                    timestamp_display=f"[{int(s//60):02d}:{int(s%60):02d} - {int(e//60):02d}:{int(e%60):02d}]",
                    text=f"Este é o depoimento extenso número {i+1}. " + ("Parágrafo detalhado de explicação jurídica com vários termos importantes. " * 4),
                    words=[],
                )
            )

        meta = TranscriptionMetadata(
            filename="audiencia_longa.mp3",
            duration_seconds=1200.0,
            formatted_duration="00:20:00",
            language="pt",
            model_size="large-v3",
            speakers_detected=3,
            transcribed_at="2026-08-17T12:00:00Z",
        )
        res = TranscriptionResult(
            job_id="job-long",
            metadata=meta,
            speakers=[
                SpeakerStats(speaker="Locutor 1", turn_count=14, total_speech_time=420.0, percentage_speech=35.0),
                SpeakerStats(speaker="Locutor 2", turn_count=13, total_speech_time=390.0, percentage_speech=32.5),
                SpeakerStats(speaker="Locutor 3", turn_count=13, total_speech_time=390.0, percentage_speech=32.5),
            ],
            dialogue=many_blocks,
            words=[],
            raw_text="Depoimentos longos",
        )
        out_file = tmp_path / "multipage.pdf"
        export_pdf(res, out_file)

        assert out_file.exists()
        assert out_file.stat().st_size > 5000

    def test_export_pdf_special_xml_escaping(self, tmp_path: Path):
        """Verify XML entities like &, <, >, \", ' do not crash ReportLab."""
        tricky_text = "Comparando valores: a < b & c > d 'aspas simples' \"aspas duplas\" — 100% aprovado."
        dialogue = [
            DialogueBlock(
                speaker="Locutor 1 <Admin & Relator>",
                start=0.0,
                end=2.0,
                timestamp_display="[00:00:00 - 00:00:02]",
                text=tricky_text,
                words=[],
            )
        ]
        meta = TranscriptionMetadata(
            filename="teste_&_<escape>.wav",
            duration_seconds=2.0,
            formatted_duration="00:00:02",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-escape",
            metadata=meta,
            speakers=[SpeakerStats(speaker="Locutor 1 <Admin & Relator>", turn_count=1, total_speech_time=2.0, percentage_speech=100.0)],
            dialogue=dialogue,
            words=[],
            raw_text=tricky_text,
        )
        out_file = tmp_path / "escape.pdf"
        export_pdf(res, out_file)
        assert out_file.exists()
        assert out_file.stat().st_size > 0


class TestTxtExporter:
    """Test suite for TXT export functionality."""

    def test_export_txt_standard_success(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "output.txt"
        result_path = export_txt(rich_transcription_result, out_file)

        assert isinstance(result_path, Path)
        assert result_path == out_file.resolve()
        assert out_file.exists()

        content = out_file.read_text(encoding="utf-8")
        assert "ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO E MINUTAGEM" in content
        assert "Arquivo de Origem: audiencia_001.mp4" in content
        assert "Duração Total: 00:00:07" in content
        assert "RESUMO DE LOCUTORES:" in content
        assert "• Locutor 1: 70.0% do áudio (4.2s, 2 falas)" in content
        assert "• Locutor 2: 30.0% do áudio (1.8s, 1 falas)" in content
        assert "[00:00:00 - 00:00:01] Locutor 1:" in content
        assert "  Olá, bom dia!" in content
        assert "[00:00:02 - 00:00:04] Locutor 2:" in content
        assert "  Bom dia, Dr. Carlos." in content
        assert "[00:00:04 - 00:00:06] Locutor 1:" in content
        assert "  Vamos iniciar a audiência." in content
        assert "Fim do Relatório — Gerado automaticamente por Estagiaúdio." in content

    def test_export_txt_empty_dialogue(self, empty_transcription_result, tmp_path: Path):
        out_file = tmp_path / "empty.txt"
        export_txt(empty_transcription_result, out_file)

        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        assert "Nenhuma fala identificada no áudio." in content

    def test_export_txt_nested_directory_creation(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "logs" / "transcripts" / "doc.txt"
        export_txt(rich_transcription_result, str(out_file))
        assert out_file.exists()
        assert out_file.parent.is_dir()

    def test_export_txt_utf8_accents_and_symbols(self, tmp_path: Path):
        text = "Ação de dissolução societária: R$ 500.000,00 — Saúde, bênção, frequência, coração, órgão."
        dialogue = [
            DialogueBlock(
                speaker="Dra. Sônia",
                start=0.0,
                end=3.0,
                timestamp_display="[00:00:00 - 00:00:03]",
                text=text,
                words=[],
            )
        ]
        meta = TranscriptionMetadata(
            filename="processo.wav",
            duration_seconds=3.0,
            formatted_duration="00:00:03",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-accents",
            metadata=meta,
            speakers=[SpeakerStats(speaker="Dra. Sônia", turn_count=1, total_speech_time=3.0, percentage_speech=100.0)],
            dialogue=dialogue,
            words=[],
            raw_text=text,
        )
        out_file = tmp_path / "accents.txt"
        export_txt(res, out_file)

        content = out_file.read_text(encoding="utf-8")
        assert text in content


class TestJsonExporter:
    """Test suite for JSON export functionality."""

    def test_export_json_standard_success(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "output.json"
        result_path = export_json(rich_transcription_result, out_file)

        assert isinstance(result_path, Path)
        assert result_path == out_file.resolve()
        assert out_file.exists()

        content = out_file.read_text(encoding="utf-8")
        data = json.loads(content)

        assert data["job_id"] == "job-rich-test-1234"
        assert data["metadata"]["filename"] == "audiencia_001.mp4"
        assert data["metadata"]["formatted_duration"] == "00:00:07"
        assert len(data["speakers"]) == 2
        assert data["speakers"][0]["speaker"] == "Locutor 1"
        assert data["speakers"][0]["percentage_speech"] == 70.0
        assert len(data["dialogue"]) == 3
        assert data["dialogue"][0]["timestamp_display"] == "[00:00:00 - 00:00:01]"
        assert len(data["words"]) == 11
        assert data["words"][0]["word"] == "Olá,"
        assert "start" in data["words"][0]
        assert "end" in data["words"][0]
        assert "probability" in data["words"][0]

        # Validate roundtrip back to Pydantic model
        reconstructed = TranscriptionResult.model_validate(data)
        assert reconstructed.job_id == rich_transcription_result.job_id
        assert len(reconstructed.dialogue) == 3

    def test_export_json_empty_dialogue(self, empty_transcription_result, tmp_path: Path):
        out_file = tmp_path / "empty.json"
        export_json(empty_transcription_result, out_file)

        assert out_file.exists()
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["dialogue"] == []
        assert data["speakers"] == []
        assert data["words"] == []
        assert data["raw_text"] == ""

    def test_export_json_nested_directory_creation(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "nested" / "schema" / "out.json"
        export_json(rich_transcription_result, str(out_file))
        assert out_file.exists()
        assert out_file.parent.is_dir()

    def test_export_json_2_space_indentation(self, rich_transcription_result, tmp_path: Path):
        out_file = tmp_path / "indent.json"
        export_json(rich_transcription_result, out_file)

        lines = out_file.read_text(encoding="utf-8").splitlines()
        # Top-level keys should be indented by 2 spaces
        assert lines[1].startswith('  "job_id":')


class TestMultiSpeakerAndLargeScale:
    """Test scale and stress with 12 speakers across all exporters."""

    @pytest.fixture
    def twelve_speaker_result(self) -> TranscriptionResult:
        speakers = []
        dialogue = []
        words = []
        for i in range(12):
            spk_name = f"Locutor {i+1} — Cargo {i+1}"
            s_time = float(i * 10)
            e_time = float((i + 1) * 10)
            w = WordTimestamp(word=f"Pronunciamento_{i+1}", original=f"Pronunciamento_{i+1}", start=s_time, end=e_time, probability=0.95)
            words.append(w)
            dialogue.append(
                DialogueBlock(
                    speaker=spk_name,
                    start=s_time,
                    end=e_time,
                    timestamp_display=f"[{int(s_time//60):02d}:{int(s_time%60):02d} - {int(e_time//60):02d}:{int(e_time%60):02d}]",
                    text=f"Declaração formal do {spk_name} em sessão plenária.",
                    words=[w],
                )
            )
            speakers.append(
                SpeakerStats(
                    speaker=spk_name,
                    turn_count=1,
                    total_speech_time=10.0,
                    percentage_speech=round(100.0 / 12.0, 2),
                )
            )

        meta = TranscriptionMetadata(
            filename="plenario_12_locutores.wav",
            duration_seconds=120.0,
            formatted_duration="00:02:00",
            language="pt",
            model_size="medium",
            speakers_detected=12,
            transcribed_at="2026-08-17T12:00:00Z",
        )
        return TranscriptionResult(
            job_id="job-12-speakers",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=words,
            raw_text="Declarações plenárias",
        )

    def test_all_exporters_handle_twelve_speakers(self, twelve_speaker_result, tmp_path: Path):
        p_docx = export_docx(twelve_speaker_result, tmp_path / "plenario.docx")
        p_pdf = export_pdf(twelve_speaker_result, tmp_path / "plenario.pdf")
        p_txt = export_txt(twelve_speaker_result, tmp_path / "plenario.txt")
        p_json = export_json(twelve_speaker_result, tmp_path / "plenario.json")

        assert p_docx.exists()
        assert p_pdf.exists()
        assert p_txt.exists()
        assert p_json.exists()

        # Check DOCX speaker table has 13 rows (1 header + 12 speakers)
        doc = Document(str(p_docx))
        assert len(doc.tables[1].rows) == 13

        # Check TXT has 12 speaker lines
        txt_content = p_txt.read_text(encoding="utf-8")
        assert "Locutor 12 — Cargo 12" in txt_content

        # Check JSON has 12 speakers
        data = json.loads(p_json.read_text(encoding="utf-8"))
        assert len(data["speakers"]) == 12
