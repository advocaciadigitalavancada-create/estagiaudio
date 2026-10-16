"""
tests.unit.test_m4_stress_cli_launcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Adversarial Stress Test Suite for Milestone 4 (CLI, Desktop Launcher, Exporters, Speaker Renaming).

Written by Challenger 2 (Empirical Challenger).
Covers:
1. CLI Argument Parsing & Permutations (all flags, all supported model choices, devices, formats)
2. CLI Error Scenarios & Exit Codes (missing args, non-existent files, bad extensions, bad choices)
3. Speaker Renaming Injection Payloads (XSS script tags, emojis, Unicode, whitespace, long strings, null bytes)
4. Desktop Launcher Configuration & Resilience (env vars, invalid ports, browser opener, SIGINT graceful exit)
5. Multi-Format Document Generation via CLI (DOCX, PDF, TXT, JSON validation)
6. Module Import & Interface Contract Integrity
"""

import html
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from docx import Document

from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.export import (
    export_docx,
    export_json,
    export_pdf,
    export_txt,
)
from app import get_server_config, main as launcher_main, open_browser_delayed, print_banner


# ============================================================================
# 1. Interface & Import Contract Stress Tests
# ============================================================================

class TestImportAndContractIntegrity:
    """Verifies that modules and interfaces adhere to standard import contracts."""

    def test_audio_converter_exports_ingest_media_or_alias(self):
        """
        Adversarial Check: Verifies whether estagiaudio.audio.converter provides
        the expected ingestion function names.
        """
        import estagiaudio.audio.converter as conv
        assert hasattr(conv, "convert_to_wav"), "converter must export convert_to_wav"
        assert hasattr(conv, "ingest_media"), "converter must export ingest_media"

    def test_main_cli_importability(self):
        """
        Tests whether main.py can be imported cleanly without ImportError.
        """
        try:
            import main
            assert hasattr(main, "create_cli_parser")
            assert hasattr(main, "process_file")
            assert hasattr(main, "main")
        except ImportError as e:
            pytest.fail(f"CRITICAL: main.py failed to import due to: {e}")

    def test_web_app_importability(self):
        """
        Tests whether estagiaudio.web.app can be imported cleanly without ImportError.
        """
        try:
            import estagiaudio.web.app as web_app
            assert hasattr(web_app, "app")
            assert hasattr(web_app, "run_pipeline")
        except ImportError as e:
            pytest.fail(f"CRITICAL: estagiaudio.web.app failed to import due to: {e}")


# ============================================================================
# 2. CLI Argument Permutations & Parsing Tests
# ============================================================================

class TestCLIArgumentPermutations:
    """Stress tests CLI parser with exhaustive argument combinations."""

    @pytest.fixture(autouse=True)
    def setup_main(self, monkeypatch):
        import estagiaudio.audio.converter as conv
        if not hasattr(conv, "ingest_audio"):
            monkeypatch.setattr(conv, "ingest_audio", conv.ingest_media, raising=False)
        import main
        self.main_mod = main

    @pytest.mark.parametrize("model_name", [
        "tiny", "tiny.en", "base", "base.en", "small", "small.en",
        "medium", "medium.en", "large-v1", "large-v2", "large-v3", "large"
    ])
    def test_cli_all_valid_model_choices(self, model_name):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args(["-i", "audio.wav", "-m", model_name])
        assert args.model == model_name

    @pytest.mark.parametrize("fmt_choice", ["all", "docx", "pdf", "txt", "json"])
    def test_cli_all_valid_format_choices(self, fmt_choice):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args(["-i", "audio.wav", "-f", fmt_choice])
        assert args.format == fmt_choice

    @pytest.mark.parametrize("device_choice", ["cpu", "cuda", "auto"])
    def test_cli_all_valid_device_choices(self, device_choice):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args(["-i", "audio.wav", "-d", device_choice])
        assert args.device == device_choice

    @pytest.mark.parametrize("speakers_arg,expected", [
        ("0", 0),
        ("1", 1),
        ("2", 2),
        ("10", 10),
    ])
    def test_cli_speaker_count_permutations(self, speakers_arg, expected):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args(["-i", "audio.wav", "-s", speakers_arg])
        assert args.speakers == expected

    @pytest.mark.parametrize("lang_arg", ["pt", "en", "es", "auto", "fr", "de"])
    def test_cli_language_permutations(self, lang_arg):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args(["-i", "audio.wav", "-l", lang_arg])
        assert args.language == lang_arg

    def test_cli_verbose_flag_variations(self):
        parser = self.main_mod.create_cli_parser()
        args_no_v = parser.parse_args(["-i", "audio.wav"])
        assert args_no_v.verbose is False

        args_v = parser.parse_args(["-i", "audio.wav", "-v"])
        assert args_v.verbose is True

        args_verbose = parser.parse_args(["-i", "audio.wav", "--verbose"])
        assert args_verbose.verbose is True

    def test_cli_full_combination(self):
        parser = self.main_mod.create_cli_parser()
        args = parser.parse_args([
            "--input", "my_video.mp4",
            "--model", "large-v3",
            "--speakers", "4",
            "--language", "pt",
            "--output-dir", "C:/custom/exports/dir with spaces",
            "--format", "pdf",
            "--device", "cuda",
            "--verbose",
        ])
        assert args.input == "my_video.mp4"
        assert args.model == "large-v3"
        assert args.speakers == 4
        assert args.language == "pt"
        assert args.output_dir == "C:/custom/exports/dir with spaces"
        assert args.format == "pdf"
        assert args.device == "cuda"
        assert args.verbose is True


# ============================================================================
# 3. CLI Error Scenarios & Exit Code Tests
# ============================================================================

class TestCLIErrorScenarios:
    """Stress tests CLI error conditions, invalid arguments, and return codes."""

    @pytest.fixture(autouse=True)
    def setup_main(self, monkeypatch):
        import estagiaudio.audio.converter as conv
        if not hasattr(conv, "ingest_audio"):
            monkeypatch.setattr(conv, "ingest_audio", conv.ingest_media, raising=False)
        import main
        self.main_mod = main

    def test_missing_input_raises_system_exit(self):
        parser = self.main_mod.create_cli_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([])
        assert exc.value.code != 0

    @pytest.mark.parametrize("invalid_model", ["huge", "whisper-v9", "unknown_model", "123"])
    def test_invalid_model_raises_system_exit(self, invalid_model):
        parser = self.main_mod.create_cli_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["-i", "audio.wav", "-m", invalid_model])
        assert exc.value.code != 0

    @pytest.mark.parametrize("invalid_fmt", ["mp3", "csv", "wav", "exe", "xml"])
    def test_invalid_format_raises_system_exit(self, invalid_fmt):
        parser = self.main_mod.create_cli_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["-i", "audio.wav", "-f", invalid_fmt])
        assert exc.value.code != 0

    @pytest.mark.parametrize("invalid_device", ["tpu", "gpu", "metal", "opencl"])
    def test_invalid_device_raises_system_exit(self, invalid_device):
        parser = self.main_mod.create_cli_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["-i", "audio.wav", "-d", invalid_device])
        assert exc.value.code != 0

    def test_nonexistent_input_file_returns_exit_code_1(self, tmp_path):
        nonexistent = tmp_path / "nonexistent_file_987654.wav"
        code = self.main_mod.main(["-i", str(nonexistent)])
        assert code == 1

    @pytest.mark.parametrize("bad_ext", [".txt", ".pdf", ".py", ".exe", ".png", ".zip", ".iso"])
    def test_unsupported_file_extension_returns_exit_code_1(self, tmp_path, bad_ext):
        bad_file = tmp_path / f"invalid_media{bad_ext}"
        bad_file.write_bytes(b"dummy payload")
        code = self.main_mod.main(["-i", str(bad_file)])
        assert code == 1

    def test_empty_directory_returns_exit_code_1(self, tmp_path):
        empty_folder = tmp_path / "empty_dir_for_test"
        empty_folder.mkdir()
        code = self.main_mod.main(["-i", str(empty_folder)])
        assert code == 1

    def test_directory_with_only_unsupported_files_returns_exit_code_1(self, tmp_path):
        bad_folder = tmp_path / "bad_files_dir"
        bad_folder.mkdir()
        (bad_folder / "notes.txt").write_text("hello")
        (bad_folder / "photo.jpg").write_bytes(b"jpg dummy")
        code = self.main_mod.main(["-i", str(bad_folder)])
        assert code == 1

    @patch("main.process_file")
    def test_main_batch_execution_success(self, mock_proc, tmp_path):
        mock_proc.return_value = True
        batch_dir = tmp_path / "batch_media"
        batch_dir.mkdir()
        (batch_dir / "f1.wav").write_bytes(b"RIFF dummy")
        (batch_dir / "f2.mp3").write_bytes(b"ID3 dummy")
        (batch_dir / "f3.opus").write_bytes(b"OggS dummy")
        (batch_dir / "f4.mp4").write_bytes(b"ftyp dummy")

        code = self.main_mod.main(["-i", str(batch_dir), "-o", str(tmp_path / "out"), "-f", "all"])
        assert code == 0
        assert mock_proc.call_count == 4

    @patch("main.process_file")
    def test_main_batch_execution_partial_failure_returns_exit_code_1(self, mock_proc, tmp_path):
        # 1 success, 1 failure
        mock_proc.side_effect = [True, False]
        batch_dir = tmp_path / "batch_fail"
        batch_dir.mkdir()
        (batch_dir / "good.wav").write_bytes(b"RIFF dummy")
        (batch_dir / "bad.wav").write_bytes(b"RIFF dummy")

        code = self.main_mod.main(["-i", str(batch_dir)])
        assert code == 1
        assert mock_proc.call_count == 2


# ============================================================================
# 4. Speaker Renaming Injection & Security Payloads
# ============================================================================

class TestSpeakerRenamingInjections:
    """Stress tests speaker renaming with adversarial injection payloads and checks exporter safety."""

    @pytest.fixture
    def sample_result(self) -> TranscriptionResult:
        words = [
            WordTimestamp(word="Audiência", original="Audiência", start=0.0, end=1.0),
            WordTimestamp(word="iniciada.", original="iniciada.", start=1.1, end=2.0),
        ]
        dialogue = [
            DialogueBlock(
                speaker="Locutor 1",
                start=0.0,
                end=2.0,
                timestamp_display="[00:00:00 - 00:00:02]",
                text="Audiência iniciada.",
                words=words,
            )
        ]
        speakers = [
            SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=2.0, percentage_speech=100.0)
        ]
        meta = TranscriptionMetadata(
            filename="audiencia.wav",
            duration_seconds=2.0,
            formatted_duration="00:00:02",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17 12:00:00",
        )
        return TranscriptionResult(
            job_id="test-inject-job",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=words,
            raw_text="Audiência iniciada.",
        )

    @pytest.mark.parametrize("payload", [
        "<script>alert(1)</script>",
        "<img src=x onerror=alert('xss')>",
        "<svg/onload=alert('XSS')>",
        "'; DROP TABLE users; --",
        "{{7*7}}",
        "José da Silva 🎙️ ⚖️",
        "田中 太郎 (Judge)",
        "Иван Петров",
        "محمد بن علي",
        "Dr. Carlos & Dra. Cláudia <Jurídico>",
        "Speaker with \"quotes\" & 'apostrophes' and <brackets>",
        "A" * 1000,  # 1,000 char long speaker name
        "   ",       # whitespace only
        "\t\n   ",   # tabs and newlines
    ])
    def test_speaker_renaming_sanitization_and_exporter_resilience(self, sample_result, payload, tmp_path):
        """
        Applies adversarial payload, tests sanitization, and verifies all 4 exporters succeed.
        """
        cleaned = payload.strip()
        if not cleaned:
            sanitized = "Locutor 1"
        else:
            sanitized = html.escape(cleaned)

        # Apply rename
        for spk in sample_result.speakers:
            if spk.speaker == "Locutor 1":
                spk.speaker = sanitized

        for block in sample_result.dialogue:
            if block.speaker == "Locutor 1":
                block.speaker = sanitized

        # Exporters must NOT crash with these payloads
        docx_path = tmp_path / f"export_{hash(payload)}.docx"
        pdf_path = tmp_path / f"export_{hash(payload)}.pdf"
        txt_path = tmp_path / f"export_{hash(payload)}.txt"
        json_path = tmp_path / f"export_{hash(payload)}.json"

        export_docx(sample_result, docx_path)
        export_pdf(sample_result, pdf_path)
        export_txt(sample_result, txt_path)
        export_json(sample_result, json_path)

        assert docx_path.exists() and docx_path.stat().st_size > 0
        assert pdf_path.exists() and pdf_path.stat().st_size > 0
        assert txt_path.exists() and txt_path.stat().st_size > 0
        assert json_path.exists() and json_path.stat().st_size > 0

        # Verify JSON content matches
        json_data = json.loads(json_path.read_text(encoding="utf-8"))
        assert json_data["speakers"][0]["speaker"] == sanitized
        assert json_data["dialogue"][0]["speaker"] == sanitized

        # Verify TXT contains sanitized or clean text
        txt_content = txt_path.read_text(encoding="utf-8")
        assert len(txt_content) > 0


# ============================================================================
# 5. Desktop Launcher Configuration & Resilience Tests
# ============================================================================

class TestDesktopLauncherResilience:
    """Stress tests desktop launcher app.py under edge configurations and signals."""

    def test_launcher_custom_environment_host_and_port(self, monkeypatch):
        monkeypatch.setenv("ESTAGIAUDIO_HOST", "0.0.0.0")
        monkeypatch.setenv("ESTAGIAUDIO_PORT", "9090")
        host, port = get_server_config()
        assert host == "0.0.0.0"
        assert port == 9090

    def test_launcher_invalid_ports_fallback_to_8000(self, monkeypatch):
        for invalid_val in ["abc", "", "-100", "None", "8000.5"]:
            monkeypatch.setenv("ESTAGIAUDIO_PORT", invalid_val)
            host, port = get_server_config()
            assert port == 8000, f"Port '{invalid_val}' should fallback to 8000"

    def test_browser_opener_delayed_success(self):
        with patch("webbrowser.open") as mock_open:
            open_browser_delayed("http://127.0.0.1:8000", delay=0.01)
            mock_open.assert_called_once_with("http://127.0.0.1:8000")

    def test_browser_opener_delayed_handles_all_exceptions(self, capsys):
        with patch("webbrowser.open", side_effect=RuntimeError("Desktop environment headless")):
            open_browser_delayed("http://127.0.0.1:8000", delay=0.01)
            captured = capsys.readouterr()
            assert "Acesse manualmente: http://127.0.0.1:8000" in captured.out

    def test_print_banner_formatting(self, capsys):
        print_banner("0.0.0.0", 9999)
        out = capsys.readouterr().out
        assert "http://0.0.0.0:9999" in out
        assert "ESTAGIAÚDIO" in out
        assert "Ctrl+C" in out

    @patch("uvicorn.run", side_effect=KeyboardInterrupt)
    @patch("threading.Thread")
    def test_launcher_main_keyboard_interrupt_clean_exit(self, mock_thread, mock_uvicorn):
        with pytest.raises(SystemExit) as exc:
            launcher_main()
        assert exc.value.code == 0

    @patch("uvicorn.run", side_effect=Exception("Port already in use"))
    @patch("threading.Thread")
    def test_launcher_main_server_error_exit_code_1(self, mock_thread, mock_uvicorn):
        with pytest.raises(SystemExit) as exc:
            launcher_main()
        assert exc.value.code == 1


# ============================================================================
# 6. Multi-Format CLI Generation Verification
# ============================================================================

class TestCLIExportFormatsVerification:
    """Verifies that all 4 formats are correctly produced via process_file / exporters."""

    @pytest.fixture
    def sample_transcription(self) -> TranscriptionResult:
        words = [
            WordTimestamp(word="Depoimento", original="Depoimento", start=0.5, end=1.5, probability=0.98),
            WordTimestamp(word="concluído.", original="concluído.", start=1.6, end=2.5, probability=0.97),
        ]
        dialogue = [
            DialogueBlock(
                speaker="Locutor 1",
                start=0.5,
                end=2.5,
                timestamp_display="[00:00:00 - 00:00:02]",
                text="Depoimento concluído.",
                words=words,
            )
        ]
        speakers = [
            SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=2.0, percentage_speech=100.0)
        ]
        meta = TranscriptionMetadata(
            filename="depoimento.mp3",
            duration_seconds=3.0,
            formatted_duration="00:00:03",
            language="pt",
            model_size="base",
            speakers_detected=1,
            transcribed_at="2026-08-17 12:00:00",
        )
        return TranscriptionResult(
            job_id="job-cli-export-verify",
            metadata=meta,
            speakers=speakers,
            dialogue=dialogue,
            words=words,
            raw_text="Depoimento concluído.",
        )

    def test_all_four_formats_generation_and_structure(self, sample_transcription, tmp_path):
        out_dir = tmp_path / "cli_exports"
        out_dir.mkdir()

        f_docx = out_dir / "depoimento.docx"
        f_pdf = out_dir / "depoimento.pdf"
        f_txt = out_dir / "depoimento.txt"
        f_json = out_dir / "depoimento.json"

        export_docx(sample_transcription, f_docx)
        export_pdf(sample_transcription, f_pdf)
        export_txt(sample_transcription, f_txt)
        export_json(sample_transcription, f_json)

        # 1. DOCX Verification
        assert f_docx.exists()
        doc = Document(str(f_docx))
        assert len(doc.tables) >= 2
        full_docx_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Depoimento concluído." in full_docx_text

        # 2. PDF Verification
        assert f_pdf.exists()
        pdf_bytes = f_pdf.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 500

        # 3. TXT Verification
        assert f_txt.exists()
        txt_text = f_txt.read_text(encoding="utf-8")
        assert "ESTAGIAÚDIO" in txt_text
        assert "[00:00:00 - 00:00:02] Locutor 1:" in txt_text
        assert "Depoimento concluído." in txt_text

        # 4. JSON Verification
        assert f_json.exists()
        json_data = json.loads(f_json.read_text(encoding="utf-8"))
        assert json_data["job_id"] == "job-cli-export-verify"
        assert json_data["metadata"]["filename"] == "depoimento.mp3"
        assert json_data["dialogue"][0]["speaker"] == "Locutor 1"
        assert len(json_data["words"]) == 2
