"""
tests.unit.test_web
~~~~~~~~~~~~~~~~~~~
Unit test suite for FastAPI REST endpoints, static asset serving,
job tracking, speaker renaming, multi-format export downloads,
and HTTP 206 Partial Content audio streaming.
"""

import io
import json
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
from estagiaudio.web.app import JOBS, JobRecord, app, run_pipeline


@pytest.fixture
def client():
    """Returns a fresh FastAPI TestClient instance."""
    return TestClient(app)


@pytest.fixture
def populated_job(tmp_path: Path):
    """Creates and registers a completed test job in the in-memory JOBS registry."""
    job_id = "test-web-job-12345"
    wav_file = tmp_path / "audio_sample.wav"
    wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00" + b"\x00" * 1000)

    words = [
        WordTimestamp(word="Olá,", original="Olá,", start=0.0, end=1.0),
        WordTimestamp(word="Carlos.", original="Carlos.", start=1.2, end=2.0),
    ]
    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.0,
            end=2.0,
            timestamp_display="[00:00:00 - 00:00:02]",
            text="Olá, Carlos.",
            words=words,
        )
    ]
    speakers = [
        SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=2.0, percentage_speech=100.0)
    ]
    metadata = TranscriptionMetadata(
        filename="gravacao_teste.wav",
        duration_seconds=2.0,
        formatted_duration="00:00:02",
        language="pt",
        model_size="base",
        speakers_detected=1,
        transcribed_at="2026-08-17 12:00:00",
    )
    result = TranscriptionResult(
        job_id=job_id,
        metadata=metadata,
        speakers=speakers,
        dialogue=dialogue,
        words=words,
        raw_text="Olá, Carlos.",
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


class TestWebRoutes:
    """Tests for UI template and static asset delivery."""

    def test_serve_index_html(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Estagiaúdio" in response.text
        assert 'id="drop-zone"' in response.text
        assert 'id="btn-transcribe"' in response.text

    def test_serve_static_css(self, client):
        response = client.get("/static/css/style.css")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]
        assert ":root" in response.text
        assert "@import" not in response.text
        assert "fonts.googleapis.com" not in response.text

    def test_serve_static_js(self, client):
        response = client.get("/static/js/app.js")
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]
        assert "drop-zone" in response.text


class TestTranscribeEndpoint:
    """Tests for POST /api/transcribe."""

    def test_transcribe_valid_file_creates_job(self, client):
        file_content = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00" + b"\x00" * 100
        files = {"file": ("test_audio.wav", io.BytesIO(file_content), "audio/wav")}
        data = {"model_size": "base", "speakers": "2", "language": "pt"}

        with patch("estagiaudio.web.app.run_pipeline") as mock_pipeline:
            response = client.post("/api/transcribe", files=files, data=data)

        assert response.status_code == 200
        payload = response.json()
        assert "job_id" in payload
        assert payload["status"] == "queued"
        assert payload["progress"] == 0.0
        assert payload["job_id"] in JOBS

    def test_transcribe_unsupported_extension_returns_400(self, client):
        files = {"file": ("script.py", io.BytesIO(b"print('hello')"), "text/plain")}
        response = client.post("/api/transcribe", files=files)
        assert response.status_code == 400
        assert "não suportado" in response.json()["detail"]

    def test_transcribe_empty_file_returns_400(self, client):
        files = {"file": ("empty.mp3", io.BytesIO(b""), "audio/mpeg")}
        response = client.post("/api/transcribe", files=files)
        assert response.status_code == 400
        assert "vazio" in response.json()["detail"]

    def test_transcribe_missing_file_returns_422(self, client):
        response = client.post("/api/transcribe", data={"model_size": "base"})
        assert response.status_code == 422


class TestJobPollingEndpoint:
    """Tests for GET /api/jobs/{job_id}."""

    def test_get_job_unknown_returns_404(self, client):
        response = client.get("/api/jobs/nonexistent-uuid-999")
        assert response.status_code == 404

    def test_get_job_completed_returns_result(self, client, populated_job):
        response = client.get(f"/api/jobs/{populated_job.job_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == populated_job.job_id
        assert data["status"] == "completed"
        assert data["progress"] == 100.0
        assert data["result"]["metadata"]["filename"] == "gravacao_teste.wav"
        assert len(data["result"]["dialogue"]) == 1


class TestSpeakerRenameEndpoint:
    """Tests for POST /api/rename-speaker."""

    def test_rename_speaker_success(self, client, populated_job):
        payload = {
            "job_id": populated_job.job_id,
            "old_name": "Locutor 1",
            "new_name": "Dr. Carlos Linzmeyer",
        }
        response = client.post("/api/rename-speaker", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["speakers"][0]["speaker"] == "Dr. Carlos Linzmeyer"
        assert data["dialogue"][0]["speaker"] == "Dr. Carlos Linzmeyer"

    def test_rename_speaker_xss_sanitization(self, client, populated_job):
        payload = {
            "job_id": populated_job.job_id,
            "old_name": "Locutor 1",
            "new_name": "<script>alert('hack')</script>",
        }
        response = client.post("/api/rename-speaker", json=payload)
        assert response.status_code == 200
        data = response.json()
        sanitized = data["speakers"][0]["speaker"]
        assert "<script>" not in sanitized
        assert "&lt;script&gt;" in sanitized

    def test_rename_speaker_unknown_job_returns_404(self, client):
        payload = {"job_id": "nonexistent-job", "old_name": "Locutor 1", "new_name": "Carlos"}
        response = client.post("/api/rename-speaker", json=payload)
        assert response.status_code == 404


class TestExportEndpoint:
    """Tests for GET /api/export/{job_id}/{format}."""

    def test_export_json(self, client, populated_job):
        response = client.get(f"/api/export/{populated_job.job_id}/json")
        assert response.status_code == 200
        assert "application/json" in response.headers["content-type"]
        data = response.json()
        assert data["job_id"] == populated_job.job_id
        assert "dialogue" in data

    def test_export_txt(self, client, populated_job):
        response = client.get(f"/api/export/{populated_job.job_id}/txt")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "ESTAGIAÚDIO" in response.text
        assert "Olá, Carlos." in response.text

    def test_export_docx(self, client, populated_job):
        response = client.get(f"/api/export/{populated_job.job_id}/docx")
        assert response.status_code == 200
        assert "wordprocessingml" in response.headers["content-type"]
        assert len(response.content) > 100

    def test_export_pdf(self, client, populated_job):
        response = client.get(f"/api/export/{populated_job.job_id}/pdf")
        assert response.status_code == 200
        assert "application/pdf" in response.headers["content-type"]
        assert response.content.startswith(b"%PDF-")

    def test_export_unsupported_format_returns_404(self, client, populated_job):
        response = client.get(f"/api/export/{populated_job.job_id}/exe")
        assert response.status_code == 404


class TestAudioStreamingEndpoint:
    """Tests for GET /api/audio/{job_id} (HTTP 206 Partial Content)."""

    def test_stream_full_content_no_range(self, client, populated_job):
        response = client.get(f"/api/audio/{populated_job.job_id}")
        assert response.status_code == 200
        assert response.headers["accept-ranges"] == "bytes"
        assert len(response.content) == populated_job.audio_path.stat().st_size

    def test_stream_partial_content_range_bytes(self, client, populated_job):
        headers = {"Range": "bytes=0-99"}
        response = client.get(f"/api/audio/{populated_job.job_id}", headers=headers)
        assert response.status_code == 206
        assert len(response.content) == 100
        assert "bytes 0-99/" in response.headers["content-range"]

    def test_stream_suffix_range_bytes(self, client, populated_job):
        total_size = populated_job.audio_path.stat().st_size
        headers = {"Range": "bytes=-50"}
        response = client.get(f"/api/audio/{populated_job.job_id}", headers=headers)
        assert response.status_code == 206
        assert len(response.content) == 50
        expected_start = total_size - 50
        assert f"bytes {expected_start}-{total_size - 1}/{total_size}" == response.headers["content-range"]

    def test_stream_out_of_bounds_range_returns_416(self, client, populated_job):
        headers = {"Range": "bytes=50000-60000"}
        response = client.get(f"/api/audio/{populated_job.job_id}", headers=headers)
        assert response.status_code == 416
        assert "Content-Range" in response.headers

    def test_stream_unknown_job_returns_404(self, client):
        response = client.get("/api/audio/unknown-job-id")
        assert response.status_code == 404


class TestEditBlockEndpoint:
    """Tests for POST /api/edit-block inline text and speaker editing."""

    def test_edit_block_text_and_speaker_success(self, client, populated_job):
        payload = {
            "job_id": populated_job.job_id,
            "block_index": 0,
            "new_text": "Olá, Dr. Carlos Linzmeyer, audiência iniciada.",
            "new_speaker": "Juiz Presidente",
        }
        response = client.post("/api/edit-block", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["dialogue"][0]["text"] == "Olá, Dr. Carlos Linzmeyer, audiência iniciada."
        assert data["dialogue"][0]["speaker"] == "Juiz Presidente"
        assert data["speakers"][0]["speaker"] == "Juiz Presidente"
        assert "audiência iniciada" in data["raw_text"]

    def test_edit_block_invalid_index_returns_400(self, client, populated_job):
        payload = {
            "job_id": populated_job.job_id,
            "block_index": 99,
            "new_text": "Texto inválido",
        }
        response = client.post("/api/edit-block", json=payload)
        assert response.status_code == 400

