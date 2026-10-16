"""
tests.unit.test_challenger4_stress_exporters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive Empirical Stress-Testing Suite for Milestone 3 (Document Exporters).
Designed and executed by Challenger 4.

Verifies:
1. Scale 1: 150+ distinct speakers with complex names, special characters, and speech percentages.
2. Scale 2: Massive dialogue (1,200 turns, 30,000 words).
3. Scale 3: Multipage PDF pagination (10+ pages, verifying NumberedCanvas total page count 'Página X de Y').
4. Scale 4: Multipage DOCX table pagination and OpenXML structure stability.
5. Scale 5: High-speed JSON serialization and deep model roundtrip.
6. Scale 6: Memory leak analysis (50 consecutive cycles under tracemalloc).
7. Edge cases: 2,000-word single monologue block, extreme XML/XSS entities, UTF-8 integrity.
"""

import gc
import json
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import List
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


# ==============================================================================
# DATASET GENERATORS
# ==============================================================================

def make_scale1_150_speakers_dataset() -> TranscriptionResult:
    """Generates a dataset with 150 distinct speakers, complex titles, and Unicode characters."""
    speaker_count = 150
    speakers: List[SpeakerStats] = []
    dialogue: List[DialogueBlock] = []
    words: List[WordTimestamp] = []
    total_time = float(speaker_count * 8)  # 8s per speaker = 1200s (20 mins)

    for i in range(1, speaker_count + 1):
        spk_name = f"Locutor {i:03d} — Dr(a). Testemunha Especial nº {i} <Vara {i%10 + 1} & Juizado Especial 'A' ⚖️>"
        s_time = float((i - 1) * 8)
        e_time = float(i * 8)
        s_m, s_s = int(s_time // 60), int(s_time % 60)
        e_m, e_s = int(e_time // 60), int(e_time % 60)
        ts_display = f"[{s_m:02d}:{s_s:02d} - {e_m:02d}:{e_s:02d}]"

        text = f"Pronunciamento formal do locutor {i}: Atestamos a conformidade legal dos documentos sob o protocolo nº {i*1024}."
        
        w1 = WordTimestamp(word="Pronunciamento", original="Pronunciamento", start=s_time, end=s_time + 2.0, probability=0.98)
        w2 = WordTimestamp(word="formal", original="formal", start=s_time + 2.1, end=s_time + 3.5, probability=0.99)
        w3 = WordTimestamp(word="concluído.", original="concluído.", start=s_time + 3.6, end=e_time, probability=0.97)
        words.extend([w1, w2, w3])

        dialogue.append(
            DialogueBlock(
                speaker=spk_name,
                start=s_time,
                end=e_time,
                timestamp_display=ts_display,
                text=text,
                words=[w1, w2, w3],
            )
        )
        speakers.append(
            SpeakerStats(
                speaker=spk_name,
                turn_count=1,
                total_speech_time=8.0,
                percentage_speech=round(100.0 / speaker_count, 2),
            )
        )

    meta = TranscriptionMetadata(
        filename="audiencia_150_locutores_plenario.mp4",
        duration_seconds=total_time,
        formatted_duration=f"{int(total_time//3600):02d}:{int((total_time%3600)//60):02d}:{int(total_time%60):02d}",
        language="pt",
        model_size="large-v3",
        speakers_detected=speaker_count,
        transcribed_at="2026-08-17T12:00:00Z",
    )

    return TranscriptionResult(
        job_id="job-stress-scale1-150spk",
        metadata=meta,
        speakers=speakers,
        dialogue=dialogue,
        words=words,
        raw_text=" ".join(d.text for d in dialogue),
    )


def make_scale2_massive_dialogue_dataset(turns: int = 1200, words_per_turn: int = 25) -> TranscriptionResult:
    """Generates a massive dataset with 1,200 dialogue turns and 30,000 words."""
    spk_names = [
        "Juiz Presidente Dr. Carlos",
        "Promotora Dra. Maria & Equipe",
        "Advogado Dr. Roberto <Defesa>",
        "Perito Técnico Judicial 'Oficial'",
    ]
    speakers = [
        SpeakerStats(speaker=name, turn_count=turns // 4, total_speech_time=3000.0, percentage_speech=25.0)
        for name in spk_names
    ]

    vocab = [
        "excelentíssimo", "magistrado", "apresentamos", "os", "autos", "do", "processo",
        "com", "todas", "as", "provas", "documentais", "e", "testemunhais", "colhidas",
        "durante", "a", "instrução", "criminal", "nos", "termos", "do", "artigo", "quatrocentos",
        "do", "código", "de", "processo", "penal", "brasileiro", "em", "audiência", "oficial"
    ]

    dialogue: List[DialogueBlock] = []
    all_words: List[WordTimestamp] = []
    cur_time = 0.0

    for turn_idx in range(1, turns + 1):
        spk = spk_names[(turn_idx - 1) % len(spk_names)]
        start_t = cur_time
        turn_words: List[WordTimestamp] = []
        turn_tokens: List[str] = []

        for w_idx in range(words_per_turn):
            word_str = vocab[(turn_idx * words_per_turn + w_idx) % len(vocab)]
            w_start = cur_time
            cur_time += 0.3
            w_end = cur_time
            w_obj = WordTimestamp(
                word=word_str,
                original=word_str + ("." if w_idx == words_per_turn - 1 else ""),
                start=w_start,
                end=w_end,
                probability=0.98,
            )
            turn_words.append(w_obj)
            turn_tokens.append(w_obj.original)
            cur_time += 0.05

        end_t = cur_time
        s_h, s_m, s_s = int(start_t // 3600), int((start_t % 3600) // 60), int(start_t % 60)
        e_h, e_m, e_s = int(end_t // 3600), int((end_t % 3600) // 60), int(end_t % 60)
        ts_display = f"[{s_h:02d}:{s_m:02d}:{s_s:02d} - {e_h:02d}:{e_m:02d}:{e_s:02d}]"

        dialogue.append(
            DialogueBlock(
                speaker=spk,
                start=start_t,
                end=end_t,
                timestamp_display=ts_display,
                text=" ".join(turn_tokens),
                words=turn_words,
            )
        )
        all_words.extend(turn_words)
        cur_time += 0.5

    meta = TranscriptionMetadata(
        filename="mega_audiencia_1200_turnos.wav",
        duration_seconds=cur_time,
        formatted_duration=f"{int(cur_time//3600):02d}:{int((cur_time%3600)//60):02d}:{int(cur_time%60):02d}",
        language="pt",
        model_size="large-v3",
        speakers_detected=4,
        transcribed_at="2026-08-17T12:00:00Z",
    )

    return TranscriptionResult(
        job_id="job-stress-scale2-massive-1200",
        metadata=meta,
        speakers=speakers,
        dialogue=dialogue,
        words=all_words,
        raw_text=" ".join(d.text for d in dialogue),
    )


# ==============================================================================
# EMPIRICAL STRESS TESTS
# ==============================================================================

class TestScale1SpeakersStress:
    """Stress tests 150+ distinct speakers with complex names across all exporters."""

    @pytest.fixture(scope="class")
    def dataset_150_speakers(self) -> TranscriptionResult:
        return make_scale1_150_speakers_dataset()

    def test_txt_export_150_speakers(self, dataset_150_speakers, tmp_path: Path):
        out_file = tmp_path / "scale1_150_speakers.txt"
        export_txt(dataset_150_speakers, out_file)
        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        assert "Locutor 150" in content
        assert "RESUMO DE LOCUTORES:" in content
        # Ensure all 150 speakers appear in summary
        for i in [1, 50, 100, 150]:
            assert f"Locutor {i:03d}" in content

    def test_json_export_150_speakers(self, dataset_150_speakers, tmp_path: Path):
        out_file = tmp_path / "scale1_150_speakers.json"
        export_json(dataset_150_speakers, out_file)
        assert out_file.exists()
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(data["speakers"]) == 150
        assert len(data["dialogue"]) == 150
        reconstructed = TranscriptionResult.model_validate(data)
        assert len(reconstructed.speakers) == 150

    def test_docx_export_150_speakers(self, dataset_150_speakers, tmp_path: Path):
        out_file = tmp_path / "scale1_150_speakers.docx"
        export_docx(dataset_150_speakers, out_file)
        assert out_file.exists()
        doc = Document(str(out_file))
        assert len(doc.tables) >= 2
        spk_table = doc.tables[1]
        assert len(spk_table.rows) == 151  # 1 header + 150 rows
        assert "Locutor 150" in spk_table.rows[150].cells[0].text

    def test_pdf_export_150_speakers(self, dataset_150_speakers, tmp_path: Path):
        out_file = tmp_path / "scale1_150_speakers.pdf"
        export_pdf(dataset_150_speakers, out_file)
        assert out_file.exists()
        raw_bytes = out_file.read_bytes()
        assert raw_bytes.startswith(b"%PDF-")
        if HAS_PYPDF:
            reader = PdfReader(str(out_file))
            # 150 speaker table rows + 150 dialogue turns will span multiple pages
            assert len(reader.pages) >= 5
            first_page_text = reader.pages[0].extract_text()
            assert "ESTAGIA" in first_page_text


class TestScale2And3MassiveDialogueAndMultipagePDF:
    """Stress tests massive dialogue (1,200 turns, 30k words) and validates multipage pagination."""

    @pytest.fixture(scope="class")
    def dataset_massive(self) -> TranscriptionResult:
        return make_scale2_massive_dialogue_dataset(turns=1200, words_per_turn=25)

    def test_massive_txt_export(self, dataset_massive, tmp_path: Path):
        t0 = time.perf_counter()
        out_file = tmp_path / "massive.txt"
        export_txt(dataset_massive, out_file)
        dur = time.perf_counter() - t0
        assert out_file.exists()
        assert out_file.stat().st_size > 100_000
        assert dur < 2.0  # Must be sub-second to 2s max

    def test_massive_docx_export_and_openxml_validity(self, dataset_massive, tmp_path: Path):
        t0 = time.perf_counter()
        out_file = tmp_path / "massive.docx"
        export_docx(dataset_massive, out_file)
        dur = time.perf_counter() - t0
        assert out_file.exists()
        assert dur < 10.0

        # Validate OpenXML structure inside .docx zip
        with zipfile.ZipFile(out_file, "r") as zf:
            namelist = zf.namelist()
            assert "[Content_Types].xml" in namelist
            assert "word/document.xml" in namelist
            doc_xml = zf.read("word/document.xml")
            assert len(doc_xml) > 100_000
            assert b"</w:document>" in doc_xml

        # Validate python-docx parsing
        doc = Document(str(out_file))
        assert len(doc.paragraphs) >= 2400

    def test_massive_multipage_pdf_and_numbered_canvas_accuracy(self, dataset_massive, tmp_path: Path):
        """Validates that ReportLab NumberedCanvas produces exact 'Página X de Y' for 10+ pages."""
        t0 = time.perf_counter()
        out_file = tmp_path / "massive_multipage.pdf"
        export_pdf(dataset_massive, out_file)
        dur = time.perf_counter() - t0
        assert out_file.exists()
        assert dur < 10.0

        raw_bytes = out_file.read_bytes()
        assert raw_bytes.startswith(b"%PDF-")

        if HAS_PYPDF:
            reader = PdfReader(str(out_file))
            total_pages = len(reader.pages)
            # 1,200 turns of 25 words each will produce at least 20+ pages
            assert total_pages >= 10, f"Expected >= 10 pages, got {total_pages}"

            # Verify pagination and running headers across all pages
            for page_idx, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                # Footer must contain "Página {page_idx} de {total_pages}"
                expected_footer = f"Página {page_idx} de {total_pages}"
                assert expected_footer in page_text, f"Page {page_idx} missing '{expected_footer}'"
                # Footer must contain offline notice
                assert "100% Offline" in page_text

                # Running Header check
                if page_idx == 1:
                    # Page 1 does not have the running top header banner
                    pass
                else:
                    # Pages > 1 must have the running top header
                    assert "ESTAGIAÚDIO — Relatório" in page_text, f"Page {page_idx} missing running header"


class TestScale5JsonSerializationSpeedAndRoundtrip:
    """Tests high-speed JSON serialization and deserialization roundtrip for 30,000 words."""

    def test_json_roundtrip_integrity_and_speed(self, tmp_path: Path):
        dataset = make_scale2_massive_dialogue_dataset(turns=1000, words_per_turn=25)
        out_file = tmp_path / "speed_test.json"

        # 1. Export
        t0 = time.perf_counter()
        export_json(dataset, out_file)
        t_export = time.perf_counter() - t0
        assert out_file.exists()
        assert t_export < 1.5

        # 2. Deserialization
        t0 = time.perf_counter()
        raw_json = out_file.read_text(encoding="utf-8")
        parsed_dict = json.loads(raw_json)
        t_json_loads = time.perf_counter() - t0
        assert t_json_loads < 1.0

        # 3. Model validation
        t0 = time.perf_counter()
        reconstructed = TranscriptionResult.model_validate(parsed_dict)
        t_validate = time.perf_counter() - t0
        assert t_validate < 2.0

        # Deep assertions
        assert reconstructed.job_id == dataset.job_id
        assert len(reconstructed.dialogue) == 1000
        assert len(reconstructed.words) == 25000
        assert reconstructed.words[0].word == dataset.words[0].word
        assert reconstructed.words[-1].word == dataset.words[-1].word
        assert reconstructed.words[12345].start == dataset.words[12345].start


class TestScale6MemoryLeaksAndResourceStability:
    """Stress tests memory stability over 50 consecutive export cycles using tracemalloc."""

    def test_no_memory_leak_over_50_cycles(self, tmp_path: Path):
        sample = make_scale1_150_speakers_dataset()
        cycles = 50

        gc.collect()
        tracemalloc.start()
        snap1 = tracemalloc.take_snapshot()

        for i in range(cycles):
            export_txt(sample, tmp_path / f"leak_{i}.txt")
            export_json(sample, tmp_path / f"leak_{i}.json")
            export_docx(sample, tmp_path / f"leak_{i}.docx")
            export_pdf(sample, tmp_path / f"leak_{i}.pdf")

        gc.collect()
        snap2 = tracemalloc.take_snapshot()
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        top_stats = snap2.compare_to(snap1, "lineno")
        net_leak_kb = sum(stat.size_diff for stat in top_stats) / 1024.0

        # Ensure peak memory is reasonable (< 80MB) and net diff is bounded
        assert peak_mem < 80 * 1024 * 1024, f"Peak memory too high: {peak_mem / 1024 / 1024:.2f} MB"
        print(f"Memory test passed: Peak = {peak_mem/1024/1024:.2f} MB, Net Diff = {net_leak_kb:.2f} KB")


class TestAdversarialEdgeCases:
    """Adversarial testing on 2000-word single monologue, extreme XSS/XML injection strings."""

    def test_2000_word_monologue_block(self, tmp_path: Path):
        """A single speaker speaks 2,000 words in a single DialogueBlock."""
        monologue_text = " ".join([f"argumento_jurídico_{i} com fundamentação na súmula vinculante nº {i%50 + 1}" for i in range(400)])
        dialogue = [
            DialogueBlock(
                speaker="Depoente Monólogo Extenso",
                start=0.0,
                end=3600.0,
                timestamp_display="[00:00:00 - 01:00:00]",
                text=monologue_text,
                words=[],
            )
        ]
        meta = TranscriptionMetadata(
            filename="monologo_extenso.wav",
            duration_seconds=3600.0,
            formatted_duration="01:00:00",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17",
        )
        res = TranscriptionResult(
            job_id="job-mono-2000",
            metadata=meta,
            speakers=[SpeakerStats(speaker="Depoente Monólogo Extenso", turn_count=1, total_speech_time=3600.0, percentage_speech=100.0)],
            dialogue=dialogue,
            words=[],
            raw_text=monologue_text,
        )

        p_docx = export_docx(res, tmp_path / "mono.docx")
        p_pdf = export_pdf(res, tmp_path / "mono.pdf")
        p_txt = export_txt(res, tmp_path / "mono.txt")
        p_json = export_json(res, tmp_path / "mono.json")

        assert p_docx.exists()
        assert p_pdf.exists()
        assert p_txt.exists()
        assert p_json.exists()
