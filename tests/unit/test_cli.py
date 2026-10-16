"""
tests.unit.test_cli
~~~~~~~~~~~~~~~~~~~
Unit test suite for standalone CLI (main.py) argument parsing,
batch execution, format filters, and error conditions.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from main import create_cli_parser, main, process_file


class TestCLIArgumentParsing:
    """Tests for CLI argparse configuration."""

    def test_parser_default_arguments(self):
        parser = create_cli_parser()
        args = parser.parse_args(["-i", "audio.mp3"])
        assert args.input == "audio.mp3"
        assert args.model == "base"
        assert args.speakers is None
        assert args.language == "pt"
        assert args.output_dir == "./output"
        assert args.format == "all"
        assert args.device == "cpu"
        assert args.verbose is False

    def test_parser_custom_arguments(self):
        parser = create_cli_parser()
        args = parser.parse_args([
            "-i", "interview.wav",
            "-m", "small",
            "-s", "3",
            "-l", "en",
            "-o", "/custom/output",
            "-f", "docx",
            "-d", "cuda",
            "-v",
        ])
        assert args.input == "interview.wav"
        assert args.model == "small"
        assert args.speakers == 3
        assert args.language == "en"
        assert args.output_dir == "/custom/output"
        assert args.format == "docx"
        assert args.device == "cuda"
        assert args.verbose is True

    def test_parser_missing_input_raises_system_exit(self):
        parser = create_cli_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_parser_invalid_format_choice_raises_system_exit(self):
        parser = create_cli_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["-i", "audio.wav", "-f", "mp3"])


class TestCLIExecution:
    """Tests for main() entrypoint and batch execution."""

    def test_main_nonexistent_input_returns_1(self, tmp_path: Path):
        missing = tmp_path / "missing_audio_xyz.wav"
        code = main(["-i", str(missing)])
        assert code == 1

    def test_main_unsupported_file_extension_returns_1(self, tmp_path: Path):
        bad_file = tmp_path / "document.pdf"
        bad_file.write_bytes(b"%PDF-1.4 dummy")
        code = main(["-i", str(bad_file)])
        assert code == 1

    def test_main_empty_directory_returns_1(self, tmp_path: Path):
        empty_dir = tmp_path / "empty_folder"
        empty_dir.mkdir()
        code = main(["-i", str(empty_dir)])
        assert code == 1

    @patch("main.process_file")
    def test_main_single_file_success(self, mock_process, tmp_path: Path):
        mock_process.return_value = True
        audio_file = tmp_path / "test.mp3"
        audio_file.write_bytes(b"ID3 dummy mp3 content")

        out_dir = tmp_path / "out"
        code = main(["-i", str(audio_file), "-o", str(out_dir), "-f", "json", "-v"])
        assert code == 0
        assert mock_process.call_count == 1

    @patch("main.process_file")
    def test_main_batch_directory_success(self, mock_process, tmp_path: Path):
        mock_process.return_value = True
        batch_dir = tmp_path / "media_batch"
        batch_dir.mkdir()

        (batch_dir / "f1.wav").write_bytes(b"RIFF dummy")
        (batch_dir / "f2.opus").write_bytes(b"OggS dummy")
        (batch_dir / "f3.mp4").write_bytes(b"ftyp dummy")

        code = main(["-i", str(batch_dir), "-f", "all"])
        assert code == 0
        assert mock_process.call_count == 3
