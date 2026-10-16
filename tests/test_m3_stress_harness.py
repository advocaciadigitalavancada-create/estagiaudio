"""
Adversarial Stress Test Suite for Estagiaúdio Milestone 3 Exporters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Empirically tests DOCX, PDF, TXT, and JSON exporters under extreme boundary conditions,
special characters, XML/XSS payloads, emojis, deeply nested paths, and massive text blocks.
"""

import json
from pathlib import Path
import pytest
from docx import Document

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False
    PdfReader = None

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


class TestAdversarialEdgeCase1EmptyTranscript:
    """Edge Case 1: 0 speakers, 0 dialogue blocks, 0 words, 0.0s duration."""

    @pytest.fixture
    def empty_result(self) -> TranscriptionResult:
        meta = TranscriptionMetadata(
            filename="empty_audio.wav",
            duration_seconds=0.0,
            formatted_duration="00:00:00",
            language="pt",
            model_size="tiny",
            speakers_detected=0,
            transcribed_at="2026-08-17T12:00:00Z",
        )
        return TranscriptionResult(
            job_id="job-empty-000",
            metadata=meta,
            speakers=[],
            dialogue=[],
            words=[],
            raw_text="",
        )

    def test_docx_empty(self, empty_result, tmp_path: Path):
        out = tmp_path / "empty.docx"
        p = export_docx(empty_result, out)
        assert p.exists()
        doc = Document(str(p))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "Nenhum locutor identificado." in text
        assert "Nenhuma fala identificada no áudio." in text

    def test_pdf_empty(self, empty_result, tmp_path: Path):
        out = tmp_path / "empty.pdf"
        p = export_pdf(empty_result, out)
        assert p.exists()
        raw = p.read_bytes()
        assert raw.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(p))
            assert len(reader.pages) >= 1
            page_text = reader.pages[0].extract_text()
            assert "ESTAGIA" in page_text
        else:
            assert len(raw) > 500

    def test_txt_empty(self, empty_result, tmp_path: Path):
        out = tmp_path / "empty.txt"
        p = export_txt(empty_result, out)
        assert p.exists()
        content = p.read_text(encoding="utf-8")
        assert "Nenhum locutor registrado." in content
        assert "Nenhuma fala identificada no áudio." in content

    def test_json_empty(self, empty_result, tmp_path: Path):
        out = tmp_path / "empty.json"
        p = export_json(empty_result, out)
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        res = TranscriptionResult.model_validate(data)
        assert res.dialogue == []
        assert res.speakers == []
        assert res.words == []


class TestAdversarialEdgeCase2SingleWord:
    """Edge Case 2: Single word transcript with 0.1s duration."""

    @pytest.fixture
    def single_word_result(self) -> TranscriptionResult:
        word = WordTimestamp(word="Sim.", original="Sim.", start=0.0, end=0.1, probability=0.99)
        dialogue = [
            DialogueBlock(
                speaker="Locutor 1",
                start=0.0,
                end=0.1,
                timestamp_display="[00:00:00 - 00:00:00]",
                text="Sim.",
                words=[word],
            )
        ]
        speakers = [
            SpeakerStats(
                speaker="Locutor 1",
                turn_count=1,
                total_speech_time=0.1,
                percentage_speech=100.0,
            )
        ]
        meta = TranscriptionMetadata(
            filename="micro.mp3",
            duration_seconds=0.1,
            formatted_duration="00:00:00",
            language="pt",
            model_size="tiny",
            speakers_detected=1,
            transcribed_at="2026-08-17T12:00:00Z",
        )
        return TranscriptionResult(
            job_id="job-micro-001",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=[word],
            raw_text="Sim.",
        )

    def test_all_exporters_single_word(self, single_word_result, tmp_path: Path):
        docx_p = export_docx(single_word_result, tmp_path / "micro.docx")
        pdf_p = export_pdf(single_word_result, tmp_path / "micro.pdf")
        txt_p = export_txt(single_word_result, tmp_path / "micro.txt")
        json_p = export_json(single_word_result, tmp_path / "micro.json")

        assert docx_p.exists()
        assert pdf_p.exists()
        assert txt_p.exists()
        assert json_p.exists()

        # DOCX check
        doc = Document(str(docx_p))
        full_doc_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Sim." in full_doc_text

        # PDF check
        raw_pdf = pdf_p.read_bytes()
        assert raw_pdf.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(pdf_p))
            assert len(reader.pages) == 1
            assert "Sim." in reader.pages[0].extract_text()

        # TXT check
        txt_content = txt_p.read_text(encoding="utf-8")
        assert "[00:00:00 - 00:00:00] Locutor 1:" in txt_content
        assert "Sim." in txt_content

        # JSON check
        data = json.loads(json_p.read_text(encoding="utf-8"))
        res = TranscriptionResult.model_validate(data)
        assert len(res.words) == 1
        assert res.words[0].word == "Sim."


class TestAdversarialEdgeCase3SpecialCharactersAndUnicode:
    """Edge Case 3: Extreme unicode, Portuguese accents, XML/HTML tags, XSS payloads, emojis."""

    @pytest.fixture
    def special_result(self) -> TranscriptionResult:
        complex_text = (
            "Ação rescisória c/c tutela antecipada nº 5001234-56.2026.8.16.0000 "
            "— Requerente: João & Filhos S/A <advocacia@joao.adv.br>. "
            "Valor da causa: R$ 2.500.000,50 (dois milhões, quinhentos mil reais e cinquenta centavos). "
            "Depoimento: 'Afirmo sob compromisso de dizer a verdade: x < y e a > b & c == d'. "
            "<script>alert('xss_attack')</script> "
            "Símbolos e emojis: ⚖️ 🎙️ 🔊 🎧 🇧🇷 👨‍⚖️ 📋 🏛️ ⚡ 🛑."
        )
        word = WordTimestamp(
            word="Ação",
            original="Ação",
            start=0.0,
            end=1.5,
            probability=0.98,
        )
        spk_name = "Dra. Cláudia & Equipe <Jurídico & Compliance> 'Titular'"
        dialogue = [
            DialogueBlock(
                speaker=spk_name,
                start=0.0,
                end=15.0,
                timestamp_display="[00:00:00 - 00:00:15]",
                text=complex_text,
                words=[word],
            )
        ]
        speakers = [
            SpeakerStats(
                speaker=spk_name,
                turn_count=1,
                total_speech_time=15.0,
                percentage_speech=100.0,
            )
        ]
        meta = TranscriptionMetadata(
            filename="processo_&_<auditoria>_\"2026\".mp3",
            duration_seconds=15.0,
            formatted_duration="00:00:15",
            language="pt",
            model_size="large-v3",
            speakers_detected=1,
            transcribed_at="2026-08-17T12:00:00Z",
        )
        return TranscriptionResult(
            job_id="job-xss-unicode-003",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=[word],
            raw_text=complex_text,
        )

    def test_docx_special_characters(self, special_result, tmp_path: Path):
        out = tmp_path / "special.docx"
        p = export_docx(special_result, out)
        assert p.exists()
        doc = Document(str(p))
        full_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Ação rescisória" in full_text
        assert "Dra. Cláudia & Equipe <Jurídico & Compliance> 'Titular'" in full_text
        assert "<script>alert('xss_attack')</script>" in full_text

    def test_pdf_special_characters_and_xml_safety(self, special_result, tmp_path: Path):
        out = tmp_path / "special.pdf"
        p = export_pdf(special_result, out)
        assert p.exists()
        raw = p.read_bytes()
        assert raw.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(p))
            assert len(reader.pages) >= 1

    def test_txt_utf8_encoding(self, special_result, tmp_path: Path):
        out = tmp_path / "special.txt"
        p = export_txt(special_result, out)
        raw_bytes = p.read_bytes()
        # Ensure no UTF-8 BOM
        assert not raw_bytes.startswith(b"\xef\xbb\xbf")
        text = p.read_text(encoding="utf-8")
        assert "Ação rescisória" in text
        assert "<script>alert('xss_attack')</script>" in text
        assert "⚖️" in text

    def test_json_utf8_roundtrip(self, special_result, tmp_path: Path):
        out = tmp_path / "special.json"
        p = export_json(special_result, out)
        raw_bytes = p.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf")
        data = json.loads(p.read_text(encoding="utf-8"))
        res = TranscriptionResult.model_validate(data)
        assert res.dialogue[0].speaker == "Dra. Cláudia & Equipe <Jurídico & Compliance> 'Titular'"
        assert "<script>" in res.dialogue[0].text


class TestAdversarialEdgeCase4DeeplyNestedPaths:
    """Edge Case 4: Deeply nested, non-existent directory trees."""

    def test_all_exporters_create_parent_directories(self, tmp_path: Path):
        meta = TranscriptionMetadata(
            filename="nested_test.wav",
            duration_seconds=1.0,
            formatted_duration="00:00:01",
            language="pt",
            model_size="tiny",
            speakers_detected=0,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-nested",
            metadata=meta,
            speakers=[],
            dialogue=[],
            words=[],
            raw_text="",
        )

        deep_docx = tmp_path / "a" / "b" / "c" / "d" / "e" / "out.docx"
        deep_pdf = tmp_path / "w" / "x" / "y" / "z" / "out.pdf"
        deep_txt = tmp_path / "1" / "2" / "3" / "4" / "out.txt"
        deep_json = tmp_path / "k" / "l" / "m" / "n" / "out.json"

        assert export_docx(res, deep_docx).exists()
        assert export_pdf(res, deep_pdf).exists()
        assert export_txt(res, deep_txt).exists()
        assert export_json(res, deep_json).exists()


class TestAdversarialEdgeCase5MassiveTextAndLongMonologue:
    """Edge Case 5: Very long contiguous block text, massive paragraphs, and 100+ turns."""

    def test_massive_single_paragraph_span_multipage(self, tmp_path: Path):
        """A single speaker speaks for 3,000 words in a single DialogueBlock."""
        long_paragraph = " ".join([f"termo_jurídico_{i} com explicação aprofundada de direito processual" for i in range(500)])
        dialogue = [
            DialogueBlock(
                speaker="Depoente Monólogo Longo",
                start=0.0,
                end=1800.0,
                timestamp_display="[00:00:00 - 00:30:00]",
                text=long_paragraph,
                words=[],
            )
        ]
        speakers = [
            SpeakerStats(
                speaker="Depoente Monólogo Longo",
                turn_count=1,
                total_speech_time=1800.0,
                percentage_speech=100.0,
            )
        ]
        meta = TranscriptionMetadata(
            filename="monologo.wav",
            duration_seconds=1800.0,
            formatted_duration="00:30:00",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-massive-mono",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=[],
            raw_text=long_paragraph,
        )

        p_docx = export_docx(res, tmp_path / "massive.docx")
        p_pdf = export_pdf(res, tmp_path / "massive.pdf")
        p_txt = export_txt(res, tmp_path / "massive.txt")
        p_json = export_json(res, tmp_path / "massive.json")

        assert p_docx.exists()
        assert p_pdf.exists()
        assert p_txt.exists()
        assert p_json.exists()

        # Validate PDF spans multiple pages and is valid
        raw_pdf = p_pdf.read_bytes()
        assert raw_pdf.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(p_pdf))
            assert len(reader.pages) >= 2
        else:
            assert p_pdf.stat().st_size > 5000

    def test_hundred_dialogue_turns_stress(self, tmp_path: Path):
        """100 dialogue turns alternating between 10 speakers."""
        dialogue = []
        speakers_dict = {}
        for i in range(100):
            spk = f"Locutor {i % 10 + 1}"
            s = float(i * 10)
            e = float((i + 1) * 10)
            dialogue.append(
                DialogueBlock(
                    speaker=spk,
                    start=s,
                    end=e,
                    timestamp_display=f"[{int(s//60):02d}:{int(s%60):02d} - {int(e//60):02d}:{int(e%60):02d}]",
                    text=f"Manifestação número {i+1} pelo {spk} nos autos processuais.",
                    words=[],
                )
            )
            if spk not in speakers_dict:
                speakers_dict[spk] = SpeakerStats(speaker=spk, turn_count=0, total_speech_time=0.0, percentage_speech=10.0)
            speakers_dict[spk].turn_count += 1
            speakers_dict[spk].total_speech_time += 10.0

        meta = TranscriptionMetadata(
            filename="sessao_100_turnos.mp3",
            duration_seconds=1000.0,
            formatted_duration="00:16:40",
            language="pt",
            model_size="medium",
            speakers_detected=10,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-100-turns",
            metadata=meta,
            speakers=list(speakers_dict.values()),
            dialogue=dialogue,
            words=[],
            raw_text="100 turnos",
        )

        p_docx = export_docx(res, tmp_path / "turns100.docx")
        p_pdf = export_pdf(res, tmp_path / "turns100.pdf")
        p_txt = export_txt(res, tmp_path / "turns100.txt")
        p_json = export_json(res, tmp_path / "turns100.json")

        assert p_docx.exists()
        assert p_pdf.exists()
        assert p_txt.exists()
        assert p_json.exists()

        # Check DOCX
        doc = Document(str(p_docx))
        assert len(doc.tables[1].rows) == 11  # Header + 10 speakers

        # Check PDF
        raw_pdf = p_pdf.read_bytes()
        assert raw_pdf.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(p_pdf))
            assert len(reader.pages) >= 3
        else:
            assert p_pdf.stat().st_size > 5000

        # Check TXT
        txt_lines = p_txt.read_text(encoding="utf-8").splitlines()
        assert len(txt_lines) > 200

        # Check JSON
        data = json.loads(p_json.read_text(encoding="utf-8"))
        assert len(data["dialogue"]) == 100
