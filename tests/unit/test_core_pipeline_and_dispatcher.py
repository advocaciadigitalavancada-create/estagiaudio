"""
tests.unit.test_core_pipeline_and_dispatcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for estagiaudio.constants, estagiaudio.export.dispatcher,
and estagiaudio.pipeline.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from estagiaudio.constants import (
    DEFAULT_EXPORT_SEQUENCE,
    EXPORT_MIME_TYPES,
    MEDIA_MIME_TYPES,
    SUPPORTED_EXPORT_FORMATS,
    SUPPORTED_MEDIA_EXTS,
)
from estagiaudio.export.dispatcher import (
    expand_export_formats,
    export_transcription,
    save_with_lock_fallback,
)
from estagiaudio.diarization.cluster import DiarizationSegment
from estagiaudio.models import (
    AudioMetadata,
    DialogueBlock,
    IngestionResult,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.pipeline import process_and_export_file, transcribe_media_file


def _sample_result() -> TranscriptionResult:
    words = [WordTimestamp(word="Olá.", original="Olá.", start=0.0, end=0.8)]
    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=0.8,
            timestamp_display="[00:00:00 - 00:00:00]",
            text="Olá.",
            words=words,
        )
    ]
    return TranscriptionResult(
        job_id="job-1",
        metadata=TranscriptionMetadata(
            filename="sample.wav",
            duration_seconds=0.8,
            formatted_duration="00:00:00",
            language="pt",
            model_size="base",
            speakers_detected=1,
            word_count=1,
        ),
        speakers=[SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=0.8, percentage_speech=100.0)],
        dialogue=dialogue,
        words=words,
        raw_text="Olá.",
    )


class TestConstantsAndDispatcher:
    def test_constants_consistency(self):
        assert set(DEFAULT_EXPORT_SEQUENCE) == SUPPORTED_EXPORT_FORMATS
        assert set(EXPORT_MIME_TYPES.keys()) == SUPPORTED_EXPORT_FORMATS
        assert SUPPORTED_MEDIA_EXTS == set(MEDIA_MIME_TYPES.keys())

    def test_expand_export_formats_preserves_order_and_deduplicates(self):
        assert expand_export_formats(["all"]) == ["docx", "pdf", "txt", "json"]
        assert expand_export_formats(["txt", "all", "docx"]) == ["txt", "docx", "pdf", "json"]
        assert expand_export_formats(["JSON", " json "]) == ["json"]

    def test_export_transcription_all_formats(self, tmp_path: Path):
        result = _sample_result()
        for fmt in DEFAULT_EXPORT_SEQUENCE:
            out_file = tmp_path / f"out.{fmt}"
            returned = export_transcription(result, out_file, fmt)
            assert returned == out_file
            assert out_file.exists()
            assert out_file.stat().st_size > 0

    def test_export_transcription_invalid_format_raises(self, tmp_path: Path):
        with pytest.raises(ValueError):
            export_transcription(_sample_result(), tmp_path / "out.exe", "exe")

    def test_save_with_lock_fallback_uses_novo_suffix_on_permission_error(self, tmp_path: Path):
        target = tmp_path / "relatorio.docx"
        seen_paths = []
        fallback_notified = []

        def fake_write(p: Path):
            seen_paths.append(p)
            if p == target:
                raise PermissionError("locked")
            p.write_text("ok", encoding="utf-8")
            return p

        res, final_path, used_fb = save_with_lock_fallback(
            fake_write,
            target,
            on_fallback=lambda orig, fb: fallback_notified.append((orig, fb)),
        )
        assert used_fb is True
        assert final_path == tmp_path / "relatorio (novo).docx"
        assert res == final_path
        assert final_path.exists()
        assert fallback_notified == [(target, final_path)]


class TestCorePipeline:
    def test_transcribe_media_file_passes_callbacks_and_device_semantics(self, tmp_path: Path):
        src = tmp_path / "clip.wav"
        src.write_bytes(b"RIFF" + b"\x00" * 40)
        wav_out = tmp_path / "work" / "j1_norm.wav"
        wav_out.parent.mkdir(parents=True, exist_ok=True)
        wav_out.write_bytes(b"RIFF" + b"\x00" * 40)

        ingestion = IngestionResult(
            job_id="j1",
            original_path=src,
            wav_path=wav_out,
            metadata=AudioMetadata(
                duration_seconds=1.0,
                sample_rate=16000,
                channels=1,
                codec="pcm_s16le",
                file_size_bytes=44,
                is_video=False,
            ),
            formatted_duration="00:00:01",
            source_sha256="abc123",
        )
        words = [WordTimestamp(word="Teste", original="Teste", start=0.0, end=1.0, probability=0.95)]
        diar = [DiarizationSegment(start=0.0, end=1.0, speaker="Locutor 1", cluster_id=0)]
        progress_events = []
        wav_events = []

        with patch("estagiaudio.pipeline.ingest_media", return_value=ingestion), \
             patch("estagiaudio.pipeline.FasterWhisperTranscriber") as mock_transcriber_cls, \
             patch("estagiaudio.pipeline.OfflineDiarizer") as mock_diarizer_cls:
            mock_transcriber_cls.return_value.transcribe.return_value = (words, "Teste", MagicMock(language="pt"))
            mock_diarizer_cls.return_value.diarize.return_value = diar

            result = transcribe_media_file(
                file_path=src,
                work_dir=tmp_path / "work",
                job_id="j1",
                model_size="base",
                speakers=None,
                language="pt",
                device=None,
                on_progress=lambda stage, pct: progress_events.append((stage, pct)),
                on_wav_ready=lambda p: wav_events.append(p),
            )

        # When device=None, FasterWhisperTranscriber is called without device override
        mock_transcriber_cls.assert_called_once_with(model_size="base")
        assert wav_events == [wav_out]
        assert [pct for _, pct in progress_events] == [40.0, 75.0, 90.0]
        assert result.metadata.source_sha256 == "abc123"
        assert len(result.dialogue) == 1

    def test_process_and_export_file_cleans_temp_and_exports_all(self, tmp_path: Path):
        src = tmp_path / "interview.wav"
        src.write_bytes(b"RIFF" + b"\x00" * 40)
        out_dir = tmp_path / "out"
        sample_res = _sample_result()

        with patch("estagiaudio.pipeline.transcribe_media_file", return_value=sample_res):
            ok = process_and_export_file(
                file_path=src,
                model_size="base",
                speakers=None,
                language="pt",
                output_dir=out_dir,
                formats=["all"],
                device="cpu",
                verbose=False,
            )

        assert ok is True
        for ext in ("docx", "pdf", "txt", "json"):
            assert (out_dir / f"interview.{ext}").exists()
