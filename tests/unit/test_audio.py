"""
tests/unit/test_audio.py
~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive unit test suite for Estagiaúdio Milestone 1:
- Pydantic models & JSON serialization (models.py)
- Magic byte validation & container header checks (probe.py)
- FFprobe stream inspection & metadata extraction (probe.py)
- FFmpeg 16kHz mono 16-bit PCM WAV conversion (converter.py)
- Duration formatting and calculation
- Corrupted media, empty files, and edge-case handling
- Subprocess timeout & missing binary resilience
"""

import math
import os
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from estagiaudio.audio import (
    AudioConversionError,
    AudioProcessingError,
    ConversionTimeoutError,
    CorruptedFileError,
    CorruptedMediaError,
    EmptyFileError,
    FFmpegNotFoundError,
    InvalidAudioDurationError,
    MissingAudioStreamError,
    NoAudioStreamError,
    UnsupportedFormatError,
    check_magic_bytes,
    convert_to_wav,
    format_duration,
    get_ffmpeg_executable,
    get_ffprobe_executable,
    ingest_media,
    parse_audio_metadata,
    probe_media,
    validate_magic_bytes,
    validate_media_file,
)
from estagiaudio.models import (
    AudioMetadata,
    DialogueBlock,
    IngestionResult,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)


# ============================================================================
# 1. Models & Serialization Tests
# ============================================================================

class TestModelsSerialization:
    """Tests for Pydantic v2 data models, validations, and serialization."""

    def test_audio_metadata_attributes_and_validation(self):
        meta = AudioMetadata(
            duration_seconds=12.34567,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
            file_size_bytes=395000,
            is_video=False,
            format_name="wav",
            bit_rate=256000,
        )
        assert meta.duration_seconds == 12.346
        assert meta.sample_rate == 16000
        assert meta.channels == 1
        assert meta.codec == "pcm_s16le"
        assert meta.file_size_bytes == 395000
        assert meta.is_video is False
        assert meta.format_name == "wav"
        assert meta.bit_rate == 256000

        dumped = meta.model_dump()
        assert dumped["duration_seconds"] == 12.346
        assert dumped["sample_rate"] == 16000

    def test_audio_metadata_rounding_and_defaults(self):
        meta = AudioMetadata(
            duration_seconds=0.0,
            sample_rate=44100,
            channels=2,
            codec="aac",
            file_size_bytes=1024,
        )
        assert meta.duration_seconds == 0.0
        assert meta.is_video is False
        assert meta.format_name is None
        assert meta.bit_rate is None

    def test_word_timestamp_precision_and_order_validator(self):
        # Normal case
        wt = WordTimestamp(
            word="palavra",
            original="Palavra,",
            start=1.23456,
            end=1.78901,
            probability=0.95,
        )
        assert wt.start == 1.235
        assert wt.end == 1.789
        assert wt.word == "palavra"
        assert wt.original == "Palavra,"
        assert wt.probability == 0.95

        # End before start auto-correction
        wt_inverted = WordTimestamp(
            word="teste",
            original="teste",
            start=5.0,
            end=3.0,
        )
        assert wt_inverted.end == 5.0

    def test_dialogue_block_and_speaker_stats_schema(self):
        wt = WordTimestamp(word="olá", original="Olá", start=0.0, end=0.4)
        block = DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=0.4,
            timestamp_display="[00:00:00 - 00:00:00]",
            text="Olá",
            words=[wt],
        )
        assert block.speaker == "Locutor 1"
        assert len(block.words) == 1
        assert block.words[0].word == "olá"

        stats = SpeakerStats(
            speaker="Locutor 1",
            turn_count=10,
            total_speech_time=120.4567,
            percentage_speech=75.333,
        )
        assert stats.turn_count == 10
        assert stats.total_speech_time == 120.457
        assert stats.percentage_speech == 75.33

    def test_speaker_stats_percentage_clamping(self):
        stats_over = SpeakerStats(speaker="L1", percentage_speech=150.0)
        assert stats_over.percentage_speech == 100.0

        stats_under = SpeakerStats(speaker="L1", percentage_speech=-10.0)
        assert stats_under.percentage_speech == 0.0

    def test_transcription_metadata_defaults(self):
        tm = TranscriptionMetadata(
            filename="meeting.mp3",
            duration_seconds=95.5,
            formatted_duration="00:01:35",
        )
        assert tm.language == "pt"
        assert tm.model_size == "base"
        assert tm.speakers_detected == 1
        assert len(tm.transcribed_at) > 0

    def test_transcription_result_json_export_and_import(self):
        meta = TranscriptionMetadata(
            filename="meeting.mp3",
            duration_seconds=120.0,
            formatted_duration="00:02:00",
            language="pt",
            model_size="base",
            speakers_detected=2,
        )
        result = TranscriptionResult(
            job_id="test-job-uuid-1234",
            metadata=meta,
            speakers=[
                SpeakerStats(speaker="Locutor 1", turn_count=2, total_speech_time=60.0, percentage_speech=50.0),
                SpeakerStats(speaker="Locutor 2", turn_count=2, total_speech_time=60.0, percentage_speech=50.0),
            ],
            dialogue=[
                DialogueBlock(
                    speaker="Locutor 1",
                    start=0.0,
                    end=60.0,
                    timestamp_display="[00:00:00 - 00:01:00]",
                    text="Início da reunião.",
                    words=[WordTimestamp(word="Início", original="Início", start=0.0, end=0.5)],
                )
            ],
            words=[WordTimestamp(word="Início", original="Início", start=0.0, end=0.5)],
            raw_text="Início da reunião.",
        )

        json_dict = result.to_json_dict()
        assert json_dict["job_id"] == "test-job-uuid-1234"
        assert len(json_dict["speakers"]) == 2

        json_str = result.to_json_str(indent=2)
        assert "test-job-uuid-1234" in json_str

        # Test model_validate_json deserialization
        restored = TranscriptionResult.model_validate_json(json_str)
        assert restored.job_id == result.job_id
        assert restored.metadata.filename == "meeting.mp3"
        assert len(restored.dialogue) == 1
        assert restored.dialogue[0].speaker == "Locutor 1"

    def test_ingestion_result_model(self, tmp_path):
        meta = AudioMetadata(
            duration_seconds=3.0,
            sample_rate=16000,
            channels=1,
            codec="pcm_s16le",
            file_size_bytes=96000,
        )
        ir = IngestionResult(
            job_id="job-abc",
            original_path=tmp_path / "in.mp3",
            wav_path=tmp_path / "out.wav",
            metadata=meta,
            formatted_duration="00:00:03",
        )
        assert ir.job_id == "job-abc"
        assert ir.formatted_duration == "00:00:03"
        assert isinstance(ir.wav_path, Path)


# ============================================================================
# 2. Magic Byte Validation Tests
# ============================================================================

class TestMagicByteValidation:
    """Tests for fast magic byte verification across all supported container formats."""

    def test_valid_wav_magic_bytes(self, tmp_path):
        wav_file = tmp_path / "test.wav"
        with wave.open(str(wav_file), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<h", 0) * 100)
        assert validate_magic_bytes(wav_file) is True
        assert validate_media_file(wav_file) is True

    def test_valid_mp3_id3_magic_bytes(self, tmp_path):
        mp3_file = tmp_path / "test_id3.mp3"
        mp3_file.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 60)
        assert validate_magic_bytes(mp3_file) is True

    def test_valid_mp3_sync_magic_bytes(self, tmp_path):
        mp3_file = tmp_path / "test_sync.mp3"
        mp3_file.write_bytes(b"\xff\xfb\x90\x64" + b"\x00" * 60)
        assert validate_magic_bytes(mp3_file) is True

    def test_valid_ogg_magic_bytes(self, tmp_path):
        ogg_file = tmp_path / "test.ogg"
        ogg_file.write_bytes(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00" + b"\x00" * 60)
        assert validate_magic_bytes(ogg_file) is True

    def test_valid_opus_magic_bytes(self, tmp_path):
        opus_file = tmp_path / "test.opus"
        opus_file.write_bytes(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00" + b"\x00" * 60)
        assert validate_magic_bytes(opus_file) is True

    def test_valid_mp4_magic_bytes(self, tmp_path):
        mp4_file = tmp_path / "test.mp4"
        mp4_file.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 60)
        assert validate_magic_bytes(mp4_file) is True

    def test_valid_m4a_magic_bytes(self, tmp_path):
        m4a_file = tmp_path / "test.m4a"
        m4a_file.write_bytes(b"\x00\x00\x00\x1cftypM4A \x00\x00\x00\x00M4A mp42isom" + b"\x00" * 60)
        assert validate_magic_bytes(m4a_file) is True

    def test_valid_mkv_magic_bytes(self, tmp_path):
        mkv_file = tmp_path / "test.mkv"
        mkv_file.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01" + b"\x00" * 60)
        assert validate_magic_bytes(mkv_file) is True

    def test_valid_webm_magic_bytes(self, tmp_path):
        webm_file = tmp_path / "test.webm"
        webm_file.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01" + b"\x00" * 60)
        assert validate_magic_bytes(webm_file) is True

    def test_valid_aac_adts_magic_bytes(self, tmp_path):
        aac_file = tmp_path / "test.aac"
        aac_file.write_bytes(b"\xff\xf1\x50\x80" + b"\x00" * 60)
        assert validate_magic_bytes(aac_file) is True

    def test_valid_aac_adif_magic_bytes(self, tmp_path):
        aac_file = tmp_path / "test_adif.aac"
        aac_file.write_bytes(b"ADIF\x00\x00" + b"\x00" * 60)
        assert validate_magic_bytes(aac_file) is True

    def test_extension_case_insensitivity(self, tmp_path):
        upper_wav = tmp_path / "TEST.WAV"
        with wave.open(str(upper_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<h", 0) * 50)
        assert validate_magic_bytes(upper_wav) is True

    def test_text_file_with_audio_extension_rejected(self, tmp_path):
        fake_mp3 = tmp_path / "document.mp3"
        fake_mp3.write_text("This is an ordinary text document disguised as MP3.")
        with pytest.raises(UnsupportedFormatError):
            validate_magic_bytes(fake_mp3)

    def test_empty_file_rejected_by_magic_bytes(self, tmp_path):
        empty = tmp_path / "zero.wav"
        empty.write_bytes(b"")
        with pytest.raises(EmptyFileError):
            validate_magic_bytes(empty)

    def test_short_file_less_than_header_size_rejected(self, tmp_path):
        short = tmp_path / "short.wav"
        short.write_bytes(b"RI")  # Only 2 bytes
        with pytest.raises(CorruptedMediaError):
            validate_magic_bytes(short)

    def test_unsupported_extension_rejected(self, tmp_path):
        exe = tmp_path / "app.exe"
        exe.write_bytes(b"MZ\x90\x00" + b"\x00" * 50)
        with pytest.raises(UnsupportedFormatError):
            validate_magic_bytes(exe)

    def test_non_existent_file_rejected(self, tmp_path):
        non_existent = tmp_path / "does_not_exist.mp3"
        with pytest.raises(AudioProcessingError):
            validate_magic_bytes(non_existent)


# ============================================================================
# 3. Media Probing Tests (FFprobe)
# ============================================================================

class TestMediaProbing:
    """Tests for FFprobe stream probing and AudioMetadata extraction."""

    def test_probe_synthetic_wav(self, synthetic_wav):
        meta = probe_media(synthetic_wav)
        assert isinstance(meta, AudioMetadata)
        assert meta.sample_rate == 16000
        assert meta.channels == 1
        assert meta.codec in ["pcm_s16le", "wav"]
        assert 0.9 <= meta.duration_seconds <= 1.1
        assert meta.is_video is False
        assert meta.file_size_bytes > 0

    def test_probe_synthetic_stereo_wav(self, synthetic_stereo_wav):
        meta = probe_media(synthetic_stereo_wav)
        assert meta.sample_rate == 44100
        assert meta.channels == 2
        assert 0.9 <= meta.duration_seconds <= 1.1
        assert meta.is_video is False

    def test_probe_mp3_audio(self, synthetic_mp3_audio):
        meta = probe_media(synthetic_mp3_audio)
        assert meta.codec in ["mp3", "mp3float"]
        assert meta.channels >= 1
        assert meta.duration_seconds > 0.8
        assert meta.is_video is False

    def test_probe_opus_audio(self, synthetic_opus_audio):
        meta = probe_media(synthetic_opus_audio)
        assert meta.codec == "opus"
        assert meta.duration_seconds > 0.8
        assert meta.is_video is False

    def test_probe_ogg_audio(self, synthetic_ogg_audio):
        meta = probe_media(synthetic_ogg_audio)
        assert meta.codec in ["vorbis", "opus"]
        assert meta.duration_seconds > 0.8
        assert meta.is_video is False

    def test_probe_m4a_audio(self, synthetic_m4a_audio):
        meta = probe_media(synthetic_m4a_audio)
        assert meta.codec == "aac"
        assert meta.duration_seconds > 0.8
        assert meta.is_video is False

    def test_probe_aac_audio(self, synthetic_aac_audio):
        meta = probe_media(synthetic_aac_audio)
        assert meta.codec == "aac"
        assert meta.duration_seconds > 0.8
        assert meta.is_video is False

    def test_probe_mp4_video_identifies_video(self, synthetic_mp4_video):
        meta = probe_media(synthetic_mp4_video)
        assert meta.is_video is True
        assert meta.channels >= 1
        assert meta.duration_seconds > 1.0

    def test_probe_mkv_video_identifies_video(self, synthetic_mkv_video):
        meta = probe_media(synthetic_mkv_video)
        assert meta.is_video is True
        assert meta.channels >= 1
        assert meta.duration_seconds > 1.0

    def test_probe_webm_video_identifies_video(self, synthetic_webm_video):
        meta = probe_media(synthetic_webm_video)
        assert meta.is_video is True
        assert meta.channels >= 1
        assert meta.duration_seconds > 1.0

    def test_probe_silent_video_raises_no_audio_stream(self, synthetic_silent_video):
        with pytest.raises((MissingAudioStreamError, NoAudioStreamError)):
            probe_media(synthetic_silent_video)

    def test_probe_non_existent_file_raises_error(self, tmp_path):
        non_existent = tmp_path / "ghost.wav"
        with pytest.raises(AudioProcessingError):
            probe_media(non_existent)

    def test_parse_audio_metadata_zero_duration_raises_error(self, tmp_path):
        dummy_file = tmp_path / "dummy.wav"
        with wave.open(str(dummy_file), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"")

        raw_data = {
            "streams": [
                {
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "16000",
                    "channels": 1,
                    "duration": "0.000000",
                }
            ],
            "format": {
                "duration": "0.000000",
                "size": "44",
            }
        }
        with pytest.raises(InvalidAudioDurationError):
            parse_audio_metadata(raw_data, dummy_file)


# ============================================================================
# 4. Audio Conversion Tests (FFmpeg -> 16kHz Mono WAV)
# ============================================================================

class TestAudioConversion:
    """Tests for FFmpeg audio extraction and resampling into standard WAV."""

    def test_convert_wav_to_16k_mono_pcm16(self, synthetic_stereo_wav, tmp_path):
        out_wav = tmp_path / "converted_16k.wav"
        res = convert_to_wav(synthetic_stereo_wav, out_wav)

        assert res.exists()
        assert res == out_wav

        # Verify WAV properties via Python's standard wave module
        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1  # Mono
            assert w.getsampwidth() == 2  # 16-bit (2 bytes)
            assert w.getframerate() == 16000  # 16kHz
            assert w.getnframes() > 0

    def test_convert_mp3_to_wav(self, synthetic_mp3_audio, tmp_path):
        out_wav = tmp_path / "from_mp3.wav"
        convert_to_wav(synthetic_mp3_audio, out_wav)

        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == 16000

    def test_convert_opus_to_wav(self, synthetic_opus_audio, tmp_path):
        out_wav = tmp_path / "from_opus.wav"
        convert_to_wav(synthetic_opus_audio, out_wav)

        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == 16000

    def test_convert_ogg_to_wav(self, synthetic_ogg_audio, tmp_path):
        out_wav = tmp_path / "from_ogg.wav"
        convert_to_wav(synthetic_ogg_audio, out_wav)

        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == 16000

    def test_convert_m4a_to_wav(self, synthetic_m4a_audio, tmp_path):
        out_wav = tmp_path / "from_m4a.wav"
        convert_to_wav(synthetic_m4a_audio, out_wav)

        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == 16000

    def test_convert_aac_to_wav(self, synthetic_aac_audio, tmp_path):
        out_wav = tmp_path / "from_aac.wav"
        convert_to_wav(synthetic_aac_audio, out_wav)

        with wave.open(str(out_wav), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == 16000

    def test_convert_mp4_video_strips_video(self, synthetic_mp4_video, tmp_path):
        out_wav = tmp_path / "from_mp4.wav"
        convert_to_wav(synthetic_mp4_video, out_wav)

        meta = probe_media(out_wav)
        assert meta.channels == 1
        assert meta.sample_rate == 16000
        assert meta.is_video is False

    def test_convert_mkv_video_strips_video(self, synthetic_mkv_video, tmp_path):
        out_wav = tmp_path / "from_mkv.wav"
        convert_to_wav(synthetic_mkv_video, out_wav)

        meta = probe_media(out_wav)
        assert meta.channels == 1
        assert meta.sample_rate == 16000
        assert meta.is_video is False

    def test_convert_webm_video_strips_video(self, synthetic_webm_video, tmp_path):
        out_wav = tmp_path / "from_webm.wav"
        convert_to_wav(synthetic_webm_video, out_wav)

        meta = probe_media(out_wav)
        assert meta.channels == 1
        assert meta.sample_rate == 16000
        assert meta.is_video is False

    def test_convert_creates_nested_parent_directories(self, synthetic_wav, tmp_path):
        nested_out = tmp_path / "a" / "b" / "c" / "output.wav"
        res = convert_to_wav(synthetic_wav, nested_out)
        assert res.exists()

    def test_convert_overwrites_existing_destination(self, synthetic_wav, tmp_path):
        dest = tmp_path / "overwrite.wav"
        dest.write_bytes(b"STALE_DATA_BUFFER")
        convert_to_wav(synthetic_wav, dest)
        assert dest.stat().st_size > 500
        with wave.open(str(dest), "rb") as w:
            assert w.getframerate() == 16000

    def test_ingest_media_high_level_pipeline(self, synthetic_mp3_audio, tmp_path):
        out_dir = tmp_path / "ingest_outputs"
        result = ingest_media(synthetic_mp3_audio, out_dir, job_id="job-999")

        assert isinstance(result, IngestionResult)
        assert result.job_id == "job-999"
        assert result.wav_path.exists()
        assert result.metadata.duration_seconds > 0.8
        assert len(result.formatted_duration) == 8  # HH:MM:SS format


# ============================================================================
# 5. Duration Formatting Tests
# ============================================================================

class TestDurationAndFormatting:
    """Tests for duration formatting helper."""

    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (0.0, "00:00:00"),
            (45.2, "00:00:45"),
            (125.0, "00:02:05"),
            (3665.0, "01:01:05"),
            (7322.0, "02:02:02"),
            (-10.0, "00:00:00"),
        ],
    )
    def test_format_duration_variations(self, seconds, expected):
        assert format_duration(seconds) == expected


# ============================================================================
# 6. Corrupted & Edge Case Handling Tests
# ============================================================================

class TestCorruptedAndEdgeCases:
    """Tests for damaged inputs, invalid paths, and anomalous file names."""

    def test_zero_byte_file_raises_corrupted_error(self, tmp_path):
        empty_wav = tmp_path / "empty.wav"
        empty_wav.write_bytes(b"")
        with pytest.raises((CorruptedFileError, CorruptedMediaError, EmptyFileError)):
            convert_to_wav(empty_wav, tmp_path / "out.wav")

    def test_truncated_wav_header_raises_error(self, tmp_path):
        bad_wav = tmp_path / "corrupt.wav"
        bad_wav.write_bytes(b"RIFF\x24\x00\x00\x00INVALID_HEADER")
        with pytest.raises((UnsupportedFormatError, CorruptedFileError, CorruptedMediaError)):
            validate_magic_bytes(bad_wav)

    def test_filename_with_spaces_accents_and_special_chars(self, tmp_path):
        weird_name = tmp_path / "áudio de reunião (cópia) [1] #test.wav"
        with wave.open(str(weird_name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<h", 100) * 1600)  # 0.1s

        out_wav = tmp_path / "out_weird.wav"
        res = convert_to_wav(weird_name, out_wav)
        assert res.exists()
        assert res.stat().st_size > 0

    def test_directory_passed_as_input_raises_error(self, tmp_path):
        dir_path = tmp_path / "fake_audio.wav"
        dir_path.mkdir()
        with pytest.raises(AudioProcessingError):
            convert_to_wav(dir_path, tmp_path / "out.wav")


# ============================================================================
# 7. Subprocess & Missing Tool Resilience Tests
# ============================================================================

class TestSubprocessAndMissingFFmpegResilience:
    """Tests for subprocess timeouts, missing executables, and process failures."""

    def test_missing_ffmpeg_raises_ffmpeg_not_found(self, synthetic_wav, tmp_path):
        with patch("shutil.which", return_value=None), patch.dict(os.environ, {}, clear=True):
            with pytest.raises(FFmpegNotFoundError):
                get_ffmpeg_executable()

    def test_missing_ffprobe_raises_ffmpeg_not_found(self):
        with patch("shutil.which", return_value=None), patch.dict(os.environ, {}, clear=True):
            with pytest.raises(FFmpegNotFoundError):
                get_ffprobe_executable()

    def test_conversion_timeout_raises_timeout_error(self, synthetic_wav, tmp_path):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)):
            with pytest.raises(ConversionTimeoutError):
                convert_to_wav(synthetic_wav, tmp_path / "out.wav", timeout_sec=1)

    def test_ffmpeg_nonzero_exit_raises_corrupted_media(self, synthetic_wav, tmp_path):
        mock_proc = MagicMock(returncode=1, stderr="Invalid data found when processing input")
        with patch("subprocess.run", return_value=mock_proc):
            with pytest.raises(CorruptedMediaError) as exc_info:
                convert_to_wav(synthetic_wav, tmp_path / "out.wav")
            assert "Invalid data" in str(exc_info.value)
