"""
tests.unit.test_adversarial_web
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Adversarial and stress-testing test suite for Milestone 4:
FastAPI REST API, HTTP 206 Byte-Range audio streaming, dynamic speaker renaming,
multi-format document export generation, and concurrent job polling.
"""

import concurrent.futures
import io
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.web.app import JOBS, JobRecord, app


@pytest.fixture
def client():
    """Returns a fresh FastAPI TestClient instance."""
    return TestClient(app)


@pytest.fixture
def completed_job_with_audio(tmp_path: Path):
    """Creates and registers a completed test job with real dummy WAV audio in JOBS."""
    job_id = "adversarial-job-test-001"
    wav_file = tmp_path / f"{job_id}.wav"
    
    # 44-byte standard WAV header + 1000 zero bytes = 1044 bytes total
    wav_content = (
        b"RIFF\x38\x04\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\xe8\x03\x00\x00"
        + b"\x00" * 1000
    )
    wav_file.write_bytes(wav_content)

    words = [
        WordTimestamp(word="Boa", original="Boa", start=0.0, end=0.4),
        WordTimestamp(word="tarde,", original="tarde,", start=0.5, end=0.9),
        WordTimestamp(word="Dr.", original="Dr.", start=1.0, end=1.3),
        WordTimestamp(word="Carlos.", original="Carlos.", start=1.4, end=2.0),
        WordTimestamp(word="Olá,", original="Olá,", start=2.5, end=2.9),
        WordTimestamp(word="tudo", original="tudo", start=3.0, end=3.3),
        WordTimestamp(word="bem?", original="bem?", start=3.4, end=4.0),
    ]

    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=2.0,
            timestamp_display="[00:00:00 - 00:00:02]",
            text="Boa tarde, Dr. Carlos.",
            words=words[:4],
        ),
        DialogueBlock(
            speaker="Locutor 2",
            start=2.5,
            end=4.0,
            timestamp_display="[00:00:02 - 00:00:04]",
            text="Olá, tudo bem?",
            words=words[4:],
        ),
    ]

    speakers = [
        SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=2.0, percentage_speech=57.14),
        SpeakerStats(speaker="Locutor 2", turn_count=1, total_speech_time=1.5, percentage_speech=42.86),
    ]

    metadata = TranscriptionMetadata(
        filename="depoimento_completo.wav",
        duration_seconds=4.0,
        formatted_duration="00:00:04",
        language="pt",
        model_size="base",
        speakers_detected=2,
        transcribed_at="2026-08-17 12:00:00",
    )

    result = TranscriptionResult(
        job_id=job_id,
        metadata=metadata,
        speakers=speakers,
        dialogue=dialogue,
        words=words,
        raw_text="Boa tarde, Dr. Carlos. Olá, tudo bem?",
    )

    record = JobRecord(
        job_id=job_id,
        status="completed",
        stage="Concluído com sucesso!",
        progress=100.0,
        result=result,
        audio_path=wav_file,
        original_path=wav_file,
    )

    JOBS[job_id] = record
    return record


class TestAdversarialByteRangeStreaming:
    """Adversarial stress-testing of HTTP 206 Byte-Range streaming."""

    def test_range_single_byte_start(self, client, completed_job_with_audio):
        """bytes=0-0: request single first byte."""
        headers = {"Range": "bytes=0-0"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        assert len(res.content) == 1
        assert res.content == b"R"
        assert res.headers["content-range"] == f"bytes 0-0/{completed_job_with_audio.audio_path.stat().st_size}"
        assert res.headers["content-length"] == "1"

    def test_range_first_1024_bytes(self, client, completed_job_with_audio):
        """bytes=0-1023: standard buffer fetch."""
        headers = {"Range": "bytes=0-1023"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        assert len(res.content) == 1024
        assert res.headers["content-range"] == f"bytes 0-1023/{completed_job_with_audio.audio_path.stat().st_size}"

    def test_range_middle_chunk(self, client, completed_job_with_audio):
        """bytes=100-200: middle slice."""
        headers = {"Range": "bytes=100-200"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        assert len(res.content) == 101
        assert res.headers["content-range"] == f"bytes 100-200/{completed_job_with_audio.audio_path.stat().st_size}"

    def test_range_open_ended_suffix(self, client, completed_job_with_audio):
        """bytes=500-: from byte 500 to EOF."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=500-"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        expected_len = total_size - 500
        assert len(res.content) == expected_len
        assert res.headers["content-range"] == f"bytes 500-{total_size - 1}/{total_size}"

    def test_range_suffix_last_100_bytes(self, client, completed_job_with_audio):
        """bytes=-100: last 100 bytes."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=-100"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        assert len(res.content) == 100
        start = total_size - 100
        assert res.headers["content-range"] == f"bytes {start}-{total_size - 1}/{total_size}"

    def test_range_suffix_larger_than_file(self, client, completed_job_with_audio):
        """bytes=-999999: suffix larger than whole file returns entire content."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=-999999"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 206
        assert len(res.content) == total_size
        assert res.headers["content-range"] == f"bytes 0-{total_size - 1}/{total_size}"

    def test_range_out_of_bounds_start_returns_416(self, client, completed_job_with_audio):
        """bytes=999999-: out of bounds start beyond EOF."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=999999-"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 416
        assert res.headers["content-range"] == f"bytes */{total_size}"

    def test_range_invalid_non_numeric_strings_return_416(self, client, completed_job_with_audio):
        """bytes=abc-def: non-numeric garbage range."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=abc-def"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 416
        assert res.headers["content-range"] == f"bytes */{total_size}"

    def test_range_inverted_boundaries_return_416(self, client, completed_job_with_audio):
        """bytes=500-100: end < start."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=500-100"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 416
        assert res.headers["content-range"] == f"bytes */{total_size}"

    def test_range_empty_hyphen_returns_416(self, client, completed_job_with_audio):
        """bytes=-: empty hyphen."""
        total_size = completed_job_with_audio.audio_path.stat().st_size
        headers = {"Range": "bytes=-"}
        res = client.get(f"/api/audio/{completed_job_with_audio.job_id}", headers=headers)
        assert res.status_code == 416
        assert res.headers["content-range"] == f"bytes */{total_size}"

    def test_stream_nonexistent_audio_returns_404(self, client):
        """Audio request for non-existent job ID."""
        res = client.get("/api/audio/non-existent-uuid-999")
        assert res.status_code == 404


class TestAdversarialConcurrencyAndPolling:
    """Stress testing concurrent job polling and background state transitions."""

    def test_rapid_concurrent_polling_under_load(self, client, completed_job_with_audio):
        """Spawns 50 concurrent requests polling /api/jobs/{job_id}."""
        job_id = completed_job_with_audio.job_id

        def fetch_job():
            return client.get(f"/api/jobs/{job_id}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(fetch_job) for _ in range(50)]
            results = [f.result() for f in futures]

        for res in results:
            assert res.status_code == 200
            data = res.json()
            assert data["job_id"] == job_id
            assert data["status"] == "completed"
            assert data["progress"] == 100.0
            assert len(data["result"]["dialogue"]) == 2

    def test_polling_during_state_mutation(self, client, completed_job_with_audio):
        """Polls job status while simultaneously renaming speakers across threads."""
        job_id = completed_job_with_audio.job_id

        def poll_job(idx):
            return client.get(f"/api/jobs/{job_id}")

        def rename_speaker(idx):
            payload = {
                "job_id": job_id,
                "old_name": "Locutor 1",
                "new_name": f"Participante {idx}",
            }
            return client.post("/api/rename-speaker", json=payload)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            poll_futures = [executor.submit(poll_job, i) for i in range(20)]
            rename_futures = [executor.submit(rename_speaker, i) for i in range(10)]
            
            all_res = [f.result() for f in poll_futures + rename_futures]

        assert all(res.status_code == 200 for res in all_res)


class TestAdversarialDynamicSpeakerRenaming:
    """Adversarial testing of speaker renaming and subsequent export propagation."""

    def test_rename_speaker_updates_result_in_place(self, client, completed_job_with_audio):
        job_id = completed_job_with_audio.job_id
        payload = {
            "job_id": job_id,
            "old_name": "Locutor 1",
            "new_name": "Carlos Linzmeyer",
        }
        res = client.post("/api/rename-speaker", json=payload)
        assert res.status_code == 200
        data = res.json()

        # Check speaker stats
        assert data["speakers"][0]["speaker"] == "Carlos Linzmeyer"
        assert data["speakers"][0]["turn_count"] == 1
        assert data["speakers"][0]["total_speech_time"] == 2.0

        # Check dialogue
        assert data["dialogue"][0]["speaker"] == "Carlos Linzmeyer"
        assert data["dialogue"][1]["speaker"] == "Locutor 2"

        # Check memory object directly
        record = JOBS[job_id]
        assert record.result.speakers[0].speaker == "Carlos Linzmeyer"
        assert record.result.dialogue[0].speaker == "Carlos Linzmeyer"

    def test_rename_speaker_with_special_characters_and_html(self, client, completed_job_with_audio):
        """Ensures HTML/XSS injection attempts are sanitized."""
        job_id = completed_job_with_audio.job_id
        payload = {
            "job_id": job_id,
            "old_name": "Locutor 2",
            "new_name": '<b onclick="alert(1)">Maria & João</b>',
        }
        res = client.post("/api/rename-speaker", json=payload)
        assert res.status_code == 200
        data = res.json()
        renamed = data["speakers"][1]["speaker"]
        assert "<b" not in renamed
        assert "&lt;b onclick=&quot;alert(1)&quot;&gt;Maria &amp; João&lt;/b&gt;" in renamed

    def test_rename_speaker_empty_string_falls_back_to_old_name(self, client, completed_job_with_audio):
        job_id = completed_job_with_audio.job_id
        payload = {
            "job_id": job_id,
            "old_name": "Locutor 2",
            "new_name": "   ",
        }
        res = client.post("/api/rename-speaker", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["speakers"][1]["speaker"] == "Locutor 2"

    def test_rename_propagates_to_subsequent_exports(self, client, completed_job_with_audio):
        """Verifies that after renaming a speaker, exports immediately reflect the new name."""
        job_id = completed_job_with_audio.job_id
        payload = {
            "job_id": job_id,
            "old_name": "Locutor 1",
            "new_name": "Carlos Advogado",
        }
        res = client.post("/api/rename-speaker", json=payload)
        assert res.status_code == 200

        # Verify TXT export contains new name
        txt_res = client.get(f"/api/export/{job_id}/txt")
        assert txt_res.status_code == 200
        txt_content = txt_res.content.decode("utf-8")
        assert "Carlos Advogado" in txt_content

        # Verify JSON export contains new name
        json_res = client.get(f"/api/export/{job_id}/json")
        assert json_res.status_code == 200
        json_data = json.loads(json_res.content.decode("utf-8"))
        assert json_data["speakers"][0]["speaker"] == "Carlos Advogado"
        assert json_data["dialogue"][0]["speaker"] == "Carlos Advogado"

    def test_rename_speaker_on_uncompleted_job_returns_400(self, client):
        job_id = "job-in-progress-99"
        JOBS[job_id] = JobRecord(job_id=job_id, status="processing", stage="Processando...", progress=50.0)
        payload = {"job_id": job_id, "old_name": "Locutor 1", "new_name": "Carlos"}
        res = client.post("/api/rename-speaker", json=payload)
        assert res.status_code == 400


class TestAdversarialMultiFormatExports:
    """Adversarial stress-testing of document exports across all 4 formats."""

    @pytest.mark.parametrize("fmt", ["docx", "pdf", "txt", "json"])
    def test_export_all_formats_valid_headers_and_content(self, client, completed_job_with_audio, fmt):
        job_id = completed_job_with_audio.job_id
        res = client.get(f"/api/export/{job_id}/{fmt}")
        assert res.status_code == 200
        content = res.content
        assert len(content) > 0

        if fmt == "docx":
            assert "openxmlformats-officedocument.wordprocessingml.document" in res.headers["content-type"]
            # Valid DOCX starts with PK zip header
            assert content.startswith(b"PK\x03\x04")
        elif fmt == "pdf":
            assert "application/pdf" in res.headers["content-type"]
            # Valid PDF starts with %PDF-
            assert content.startswith(b"%PDF-")
        elif fmt == "txt":
            assert "text/plain" in res.headers["content-type"]
            text = content.decode("utf-8")
            assert "ESTAGIAÚDIO" in text
            assert "[00:00:00 - 00:00:02]" in text
        elif fmt == "json":
            assert "application/json" in res.headers["content-type"]
            parsed = json.loads(content.decode("utf-8"))
            assert parsed["job_id"] == job_id
            assert "speakers" in parsed
            assert "dialogue" in parsed
            assert "words" in parsed

    def test_export_invalid_format_returns_404(self, client, completed_job_with_audio):
        job_id = completed_job_with_audio.job_id
        for bad_fmt in ["zip", "exe", "csv", "mp3", "html", "tar"]:
            res = client.get(f"/api/export/{job_id}/{bad_fmt}")
            assert res.status_code == 404

    def test_export_uncompleted_job_returns_404(self, client):
        job_id = "job-not-done-88"
        JOBS[job_id] = JobRecord(job_id=job_id, status="queued", stage="Na fila...", progress=0.0)
        res = client.get(f"/api/export/{job_id}/docx")
        assert res.status_code == 404


class TestAdversarialUploadValidation:
    """Adversarial input validation on POST /api/transcribe."""

    def test_upload_zero_byte_file_returns_400(self, client):
        files = {"file": ("empty.wav", io.BytesIO(b""), "audio/wav")}
        res = client.post("/api/transcribe", files=files)
        assert res.status_code == 400
        assert "vazio" in res.json()["detail"].lower()

    def test_upload_disallowed_extension_returns_400(self, client):
        disallowed = [
            ("virus.exe", b"MZ dummy"),
            ("payload.sh", b"#!/bin/bash"),
            ("doc.pdf", b"%PDF-1.4 dummy"),
            ("archive.zip", b"PK\x03\x04 dummy"),
        ]
        for name, data in disallowed:
            files = {"file": (name, io.BytesIO(data), "application/octet-stream")}
            res = client.post("/api/transcribe", files=files)
            assert res.status_code == 400
            assert "não suportado" in res.json()["detail"].lower()

    def test_upload_missing_file_payload_returns_422(self, client):
        res = client.post("/api/transcribe", data={"model_size": "base"})
        assert res.status_code == 422
