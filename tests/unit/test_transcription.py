"""
tests.unit.test_transcription
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit test suite for the Speech-to-Text (STT) transcription engine and timestamp modules.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from estagiaudio.models import TranscriptionMetadata, WordTimestamp
from estagiaudio.transcription.engine import (
    FasterWhisperTranscriber,
    SUPPORTED_MODELS,
    WhisperEngineConfig,
    WhisperTranscriber,
)
from estagiaudio.transcription.timestamp import (
    extract_all_word_timestamps,
    extract_word_timestamps_from_segment,
    normalize_word_timestamp,
)
from tests.conftest import MockSegment, MockTranscriptionInfo, MockWhisperModel, MockWord


class TestWhisperEngineConfig:
    """Tests for WhisperEngineConfig resolution and parameters."""

    def test_default_config_properties(self):
        config = WhisperEngineConfig()
        assert config.model_size == "base"
        assert config.device == "auto"
        assert config.compute_type == "auto"
        assert config.cpu_threads == 4
        assert "models" in config.download_root

    def test_resolve_cpu_and_int8_on_auto(self):
        config = WhisperEngineConfig(device="cpu", compute_type="auto")
        device, compute = config.resolve_device_and_compute_type()
        assert device == "cpu"
        assert compute == "int8"

    def test_resolve_explicit_parameters(self):
        config = WhisperEngineConfig(model_size="tiny", device="cpu", compute_type="float32")
        device, compute = config.resolve_device_and_compute_type()
        assert device == "cpu"
        assert compute == "float32"

    def test_resolve_cuda_auto_computetype(self):
        config = WhisperEngineConfig(device="cuda", compute_type="auto")
        device, compute = config.resolve_device_and_compute_type()
        assert device == "cuda"
        assert compute == "float16"


class TestWordTimestampExtraction:
    """Tests for word timestamp extraction and normalization."""

    def test_normalize_word_timestamp_clean_and_original(self):
        w = normalize_word_timestamp(
            word="  Tribunal,  ",
            original=" Tribunal, ",
            start=1.23456,
            end=2.34567,
            probability=0.98765,
        )
        assert w.word == "Tribunal,"
        assert w.original == " Tribunal, "
        assert w.start == 1.235
        assert w.end == 2.346
        assert w.probability == 0.9877

    def test_normalize_word_timestamp_clamps_negative_and_order(self):
        w = normalize_word_timestamp(
            word="Teste",
            start=-5.0,
            end=-2.0,
            probability=1.5,
        )
        assert w.start == 0.0
        assert w.end == 0.0
        assert w.probability == 1.0

    def test_extract_words_from_mock_segment_with_words(self):
        seg = MockSegment(
            id=1,
            start=0.0,
            end=2.0,
            text="Olá mundo",
            words=[
                MockWord(start=0.1, end=0.8, word="Olá", probability=0.99),
                MockWord(start=0.9, end=1.8, word="mundo", probability=0.95),
            ],
        )
        words = extract_word_timestamps_from_segment(seg)
        assert len(words) == 2
        assert words[0].word == "Olá"
        assert words[0].start == 0.1
        assert words[0].end == 0.8
        assert words[1].word == "mundo"
        assert words[1].start == 0.9
        assert words[1].end == 1.8

    def test_extract_words_interpolates_when_no_words_attached(self):
        seg = MockSegment(
            id=1,
            start=1.0,
            end=3.0,
            text="Primeiro segundo terceiro",
            words=[],
        )
        words = extract_word_timestamps_from_segment(seg)
        assert len(words) == 3
        assert words[0].word == "Primeiro"
        assert words[0].start == 1.0
        assert words[2].word == "terceiro"
        assert words[2].end == 3.0

    def test_extract_words_from_dict_structure(self):
        seg_dict = {
            "start": 0.5,
            "end": 2.5,
            "text": "Audiência iniciada",
            "words": [
                {"word": "Audiência", "start": 0.5, "end": 1.4, "probability": 0.99},
                {"word": "iniciada", "start": 1.5, "end": 2.5, "probability": 0.98},
            ],
        }
        words = extract_word_timestamps_from_segment(seg_dict)
        assert len(words) == 2
        assert words[0].word == "Audiência"
        assert words[1].word == "iniciada"

    def test_extract_all_word_timestamps_global_monotonicity(self):
        seg1 = MockSegment(
            id=1, start=0.0, end=2.0, text="A B",
            words=[MockWord(0.0, 1.0, "A"), MockWord(1.0, 2.0, "B")]
        )
        # Disordered segment timestamps should be monotonic
        seg2 = MockSegment(
            id=2, start=1.5, end=3.5, text="C D",
            words=[MockWord(1.2, 2.5, "C"), MockWord(2.6, 3.5, "D")]
        )
        words = extract_all_word_timestamps([seg1, seg2])
        assert len(words) == 4
        for i in range(len(words) - 1):
            assert words[i].start <= words[i + 1].start
            assert words[i].end <= words[i + 1].end


class TestFasterWhisperTranscriber:
    """Tests for FasterWhisperTranscriber inference and model integration."""

    @pytest.mark.parametrize("model_name", ["tiny", "base", "small", "medium", "large-v3"])
    def test_supported_models_instantiation(self, model_name):
        mock_model = MockWhisperModel(model_size_or_path=model_name)
        transcriber = FasterWhisperTranscriber(
            model_size=model_name,
            device="cpu",
            compute_type="int8",
            model_instance=mock_model,
        )
        assert transcriber.model_size == model_name
        assert transcriber.resolved_device == "cpu"
        assert transcriber.resolved_compute_type == "int8"

    def test_unsupported_model_size_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported model size"):
            FasterWhisperTranscriber(model_size="invalid-whisper-model-xyz")

    def test_transcribe_with_portuguese_default(self, sample_single_speaker_wav):
        mock_model = MockWhisperModel(model_size_or_path="base")
        mock_model.custom_transcript = [(0.0, 3.0, "Este é um teste em português.")]
        transcriber = FasterWhisperTranscriber(model_size="base", model_instance=mock_model)

        words, raw_text, meta = transcriber.transcribe(sample_single_speaker_wav, language="pt")

        assert len(words) == 6
        assert "português" in raw_text
        assert meta.language == "pt"
        assert meta.model_size == "base"
        assert meta.speakers_detected == 1
        assert meta.duration_seconds > 0.0

    def test_transcribe_auto_language_detection(self, sample_single_speaker_wav):
        mock_model = MockWhisperModel(model_size_or_path="base")
        transcriber = FasterWhisperTranscriber(model_size="base", model_instance=mock_model)

        words, raw_text, meta = transcriber.transcribe(sample_single_speaker_wav, language="auto")
        assert meta.language == "pt"
        assert len(words) > 0

    def test_transcribe_silent_audio_returns_empty_cleanly(self, sample_silent_wav):
        mock_model = MockWhisperModel(model_size_or_path="base")
        mock_model.is_silent_audio = True
        transcriber = FasterWhisperTranscriber(model_size="base", model_instance=mock_model)

        words, raw_text, meta = transcriber.transcribe(sample_silent_wav)
        assert words == []
        assert raw_text == ""
        assert meta.speakers_detected == 0

    def test_transcribe_nonexistent_file_raises_filenotfound(self):
        mock_model = MockWhisperModel(model_size_or_path="base")
        transcriber = FasterWhisperTranscriber(model_size="base", model_instance=mock_model)

        with pytest.raises(FileNotFoundError):
            transcriber.transcribe("non_existent_audio_path_9876.wav")

    def test_whisper_transcriber_alias_compatibility(self):
        mock_model = MockWhisperModel(model_size_or_path="tiny")
        transcriber = WhisperTranscriber(model_size="tiny", model_instance=mock_model)
        assert isinstance(transcriber, FasterWhisperTranscriber)
