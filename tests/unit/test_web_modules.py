"""
tests.unit.test_web_modules
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Direct unit tests for estagiaudio.web.jobs, estagiaudio.web.streaming,
and estagiaudio.web.schemas.
"""

from pathlib import Path

import pytest

from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.web.app import JOBS as APP_JOBS
from estagiaudio.web.jobs import (
    JOBS,
    JobRecord,
    edit_block_in_job,
    get_job,
    rename_speaker_in_job,
)
from estagiaudio.web.schemas import EditDialogueBlockRequest, RenameSpeakerRequest
from estagiaudio.web.streaming import build_audio_stream_response


def _make_job(job_id: str, wav_path: Path) -> JobRecord:
    words = [
        WordTimestamp(word="Bom", original="Bom", start=0.0, end=0.5),
        WordTimestamp(word="dia.", original="dia.", start=0.5, end=1.0),
    ]
    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=1.0,
            timestamp_display="[00:00:00 - 00:00:01]",
            text="Bom dia.",
            words=words,
        )
    ]
    result = TranscriptionResult(
        job_id=job_id,
        metadata=TranscriptionMetadata(
            filename="sample.wav",
            duration_seconds=1.0,
            formatted_duration="00:00:01",
            language="pt",
            model_size="base",
            speakers_detected=1,
            word_count=2,
        ),
        speakers=[SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=1.0, percentage_speech=100.0)],
        dialogue=dialogue,
        words=words,
        raw_text="Bom dia.",
    )
    return JobRecord(job_id=job_id, status="completed", progress=100.0, result=result, audio_path=wav_path)


class TestWebModules:
    def test_jobs_shared_identity_between_app_and_jobs_module(self):
        assert APP_JOBS is JOBS

    def test_schemas_validation(self):
        req1 = RenameSpeakerRequest(job_id="j1", old_name="Locutor 1", new_name="Carlos")
        req2 = EditDialogueBlockRequest(job_id="j1", block_index=0, new_text="Olá")
        assert req1.new_name == "Carlos"
        assert req2.block_index == 0

    def test_rename_and_edit_block_in_job(self, tmp_path: Path):
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFF" + b"\x00" * 30)
        job = _make_job("job-mod-1", wav)
        JOBS[job.job_id] = job
        try:
            assert get_job("job-mod-1") is job

            res = rename_speaker_in_job(job, "Locutor 1", "<b>Juiz</b>")
            assert res.dialogue[0].speaker == "&lt;b&gt;Juiz&lt;/b&gt;"

            res = edit_block_in_job(job, 0, new_text="Boa tarde.", new_speaker="Dr. Carlos")
            assert res.dialogue[0].text == "Boa tarde."
            assert res.dialogue[0].speaker == "Dr. Carlos"
            assert res.raw_text == "Boa tarde."

            with pytest.raises(IndexError):
                edit_block_in_job(job, 5, new_text="x")
        finally:
            JOBS.pop(job.job_id, None)

    def test_streaming_responses_200_206_416(self, tmp_path: Path):
        wav = tmp_path / "stream.wav"
        wav.write_bytes(b"0123456789" * 10)  # 100 bytes

        full_resp = build_audio_stream_response(wav, None)
        assert full_resp.status_code == 200
        assert full_resp.headers["accept-ranges"] == "bytes"

        part_resp = build_audio_stream_response(wav, "bytes=10-19")
        assert part_resp.status_code == 206
        assert part_resp.body == b"0123456789"
        assert part_resp.headers["content-range"] == "bytes 10-19/100"

        bad_resp = build_audio_stream_response(wav, "bytes=500-600")
        assert bad_resp.status_code == 416
        assert bad_resp.headers["content-range"] == "bytes */100"
