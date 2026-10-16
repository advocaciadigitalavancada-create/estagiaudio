"""
estagiaudio.web.app
~~~~~~~~~~~~~~~~~~~
FastAPI REST API & Delivery Server for Estagiaúdio.
Provides local web interface, background transcription job management,
real-time speaker renaming, multi-format export downloads,
and HTTP 206 Partial Content audio streaming.
100% offline with zero external network dependencies.
"""

import html
import os
import re
import tempfile
import threading
import urllib.parse
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from estagiaudio.alignment.aligner import SpeechAligner, build_transcription_result
from estagiaudio.audio.converter import convert_to_wav, ingest_media
from estagiaudio.audio.probe import probe_media
from estagiaudio.diarization.cluster import OfflineDiarizer
from estagiaudio.export.docx_exporter import export_docx
from estagiaudio.export.json_exporter import export_json
from estagiaudio.export.pdf_exporter import export_pdf
from estagiaudio.export.txt_exporter import export_txt
from estagiaudio.models import (
    AudioMetadata,
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.transcription.engine import FasterWhisperTranscriber
from estagiaudio.transcription.timestamp import extract_all_word_timestamps

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

ALLOWED_EXTENSIONS = {".opus", ".ogg", ".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mkv", ".webm"}
ALLOWED_EXPORT_FORMATS = {"docx", "pdf", "txt", "json"}


@dataclass
class JobRecord:
    """In-memory state container for an audio transcription job."""
    job_id: str
    status: str = "queued"  # "queued", "processing", "completed", "failed"
    stage: str = "Iniciando..."
    progress: float = 0.0
    error: Optional[str] = None
    result: Optional[TranscriptionResult] = None
    audio_path: Optional[Path] = None
    original_path: Optional[Path] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# Thread-safe global job store
_JOBS_LOCK = threading.Lock()
JOBS: Dict[str, JobRecord] = {}


class RenameSpeakerRequest(BaseModel):
    """Payload schema for renaming a speaker."""
    job_id: str = Field(..., description="Job identifier")
    old_name: str = Field(..., description="Current speaker name (e.g. 'Locutor 1')")
    new_name: str = Field(..., description="New speaker name (e.g. 'Carlos')")


class EditDialogueBlockRequest(BaseModel):
    """Payload schema for editing a specific dialogue block's text and/or speaker."""
    job_id: str = Field(..., description="Job identifier")
    block_index: int = Field(..., ge=0, description="Zero-based index of the dialogue block")
    new_text: Optional[str] = Field(None, description="Updated text for this dialogue block")
    new_speaker: Optional[str] = Field(None, description="Updated speaker name for this dialogue block")



# FastAPI Application Instance
app = FastAPI(
    title="Estagiaúdio API",
    description="100% Offline Audio & Video Transcription with Speaker Diarization and Minutagem",
    version="1.0.0",
)

# Mount Static Assets
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def run_pipeline(
    job_id: str,
    file_path: Path,
    model_size: str = "base",
    speakers: int = 0,
    language: str = "pt",
):
    """
    Executes the full Estagiaúdio ingestion -> STT -> Diarization -> Alignment pipeline.
    Runs asynchronously in a background worker thread.
    """
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.status = "processing"
        job.stage = "Convertendo áudio para 16kHz mono..."
        job.progress = 15.0

    try:
        job_temp_dir = file_path.parent

        # 1. Ingestion & WAV Normalization
        try:
            ingestion = ingest_media(file_path, output_dir=job_temp_dir, job_id=job_id)
            wav_path = Path(ingestion.wav_path)
            meta_probe = ingestion.metadata
            formatted_dur = ingestion.formatted_duration
        except Exception:
            # Fallback direct conversion / probing
            wav_path = job_temp_dir / f"{job_id}_norm.wav"
            convert_to_wav(file_path, wav_path)
            meta_probe = probe_media(file_path)
            dur_secs = meta_probe.duration_seconds
            hrs = int(dur_secs // 3600)
            mins = int((dur_secs % 3600) // 60)
            secs = int(dur_secs % 60)
            formatted_dur = f"{hrs:02d}:{mins:02d}:{secs:02d}"

        with _JOBS_LOCK:
            job.audio_path = wav_path
            job.stage = "Transcrevendo fala com Whisper..."
            job.progress = 40.0

        # 2. Speech-to-Text Transcription
        transcriber = FasterWhisperTranscriber(model_size=model_size)
        lang_arg = None if language in ["auto", None] else language
        words, raw_text, stt_meta = transcriber.transcribe(
            wav_path,
            language=lang_arg,
            word_timestamps=True,
        )

        with _JOBS_LOCK:
            job.stage = "Identificando e separando locutores..."
            job.progress = 75.0

        # 3. Offline Diarization
        diarizer = OfflineDiarizer()
        spk_count = speakers if (speakers and speakers > 0) else None
        diar_segments = diarizer.diarize(wav_path, num_speakers=spk_count)

        with _JOBS_LOCK:
            job.stage = "Alinhando palavras e formatando minutagem..."
            job.progress = 90.0

        # 4. Alignment & Minutagem Consolidation
        transcription_meta = TranscriptionMetadata(
            filename=file_path.name,
            duration_seconds=meta_probe.duration_seconds,
            formatted_duration=formatted_dur,
            language=getattr(stt_meta, "language", language) or language,
            model_size=model_size,
            speakers_detected=len(set(s.speaker for s in diar_segments)) if diar_segments else 1,
            transcribed_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            source_sha256=getattr(ingestion, "source_sha256", "") if 'ingestion' in locals() else "",
            file_size_bytes=meta_probe.file_size_bytes if hasattr(meta_probe, "file_size_bytes") else file_path.stat().st_size,
            word_count=len(words),
        )

        final_result = build_transcription_result(
            job_id=job_id,
            metadata=transcription_meta,
            words=words,
            speaker_segments=diar_segments,
            raw_text=raw_text,
        )

        with _JOBS_LOCK:
            job.result = final_result
            job.status = "completed"
            job.stage = "Concluído com sucesso!"
            job.progress = 100.0

    except Exception as exc:
        with _JOBS_LOCK:
            job.status = "failed"
            job.stage = "Falha no processamento"
            job.error = str(exc)
            job.progress = 0.0


# ============================================================================
# Web Routes & API Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
def serve_index():
    """Serves the offline HTML5 application template."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Template index.html não encontrado.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"), status_code=200)


@app.post("/api/transcribe")
async def api_transcribe(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_size: str = Form("base"),
    speakers: int = Form(0),
    language: str = Form("pt"),
):
    """
    Accepts media file upload and initiates offline transcription job.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nome de arquivo inválido.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato de arquivo '{ext}' não suportado. Extensões permitidas: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    job_id = str(uuid.uuid4())
    job_dir = Path(tempfile.gettempdir()) / "estagiaudio_jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = Path(file.filename).name
    if not safe_filename:
        safe_filename = f"upload_{job_id}{ext}"
    saved_file_path = job_dir / safe_filename
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="O arquivo enviado está vazio (0 bytes).")

    saved_file_path.write_bytes(content)

    job_record = JobRecord(
        job_id=job_id,
        status="queued",
        stage="Iniciando...",
        progress=0.0,
        original_path=saved_file_path,
        audio_path=saved_file_path,
    )

    with _JOBS_LOCK:
        JOBS[job_id] = job_record

    background_tasks.add_task(
        run_pipeline,
        job_id=job_id,
        file_path=saved_file_path,
        model_size=model_size,
        speakers=speakers,
        language=language,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "stage": "Iniciando...",
        "progress": 0.0,
    }


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    """
    Returns polling status and full transcription result for a given job.
    """
    with _JOBS_LOCK:
        job = JOBS.get(job_id)

    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' não encontrado.")

    qa_samples = []
    if job.result:
        from estagiaudio.quality.sampler import extract_qa_samples
        qa_samples = [s.model_dump() for s in extract_qa_samples(job.result)]

    return {
        "job_id": job.job_id,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "error": job.error,
        "result": job.result.to_json_dict() if job.result else None,
        "qa_samples": qa_samples,
    }


@app.post("/api/rename-speaker")
def api_rename_speaker(req: RenameSpeakerRequest):
    """
    Renames a speaker across dialogue blocks and speaker statistics.
    """
    with _JOBS_LOCK:
        job = JOBS.get(req.job_id)

    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{req.job_id}' não encontrado.")

    if not job.result:
        raise HTTPException(status_code=400, detail="O job ainda não possui resultado de transcrição.")

    # Sanitize new speaker name
    cleaned_name = req.new_name.strip()
    if not cleaned_name:
        cleaned_name = req.old_name
    sanitized_name = html.escape(cleaned_name)

    result = job.result

    # Update in SpeakerStats
    for spk in result.speakers:
        if spk.speaker == req.old_name:
            spk.speaker = sanitized_name

    # Update in DialogueBlocks
    for block in result.dialogue:
        if block.speaker == req.old_name:
            block.speaker = sanitized_name

    # Recalculate speaker stats in case two speakers were merged into the same name
    aligner = SpeechAligner()
    result.speakers = aligner.calculate_speaker_stats(result.dialogue)
    result.metadata.speakers_detected = max(1, len(result.speakers)) if result.dialogue else 0

    return result.to_json_dict()


@app.post("/api/edit-block")
def api_edit_block(req: EditDialogueBlockRequest):
    """
    Edits the text and/or speaker of a single dialogue block and recalculates
    speaker statistics and raw_text so exports reflect the manual corrections.
    """
    with _JOBS_LOCK:
        job = JOBS.get(req.job_id)

    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{req.job_id}' não encontrado.")

    if not job.result:
        raise HTTPException(status_code=400, detail="O job ainda não possui resultado de transcrição.")

    result = job.result
    if req.block_index < 0 or req.block_index >= len(result.dialogue):
        raise HTTPException(status_code=400, detail=f"Índice de bloco inválido: {req.block_index}.")

    target_block = result.dialogue[req.block_index]

    if req.new_text is not None:
        cleaned_text = req.new_text.strip()
        if cleaned_text:
            target_block.text = html.escape(cleaned_text)

    if req.new_speaker is not None:
        cleaned_spk = req.new_speaker.strip()
        if cleaned_spk:
            target_block.speaker = html.escape(cleaned_spk)

    aligner = SpeechAligner()
    result.speakers = aligner.calculate_speaker_stats(result.dialogue)
    result.metadata.speakers_detected = max(1, len(result.speakers)) if result.dialogue else 0
    result.raw_text = " ".join(b.text for b in result.dialogue if b.text).strip()

    return result.to_json_dict()


@app.get("/api/export/{job_id}/{fmt}")
def api_export_document(job_id: str, fmt: str):
    """
    Generates and downloads the transcription in DOCX, PDF, TXT, or JSON format.
    """
    fmt_lower = fmt.lower().strip()
    if fmt_lower not in ALLOWED_EXPORT_FORMATS:
        raise HTTPException(
            status_code=404,
            detail=f"Formato '{fmt}' não suportado. Formatos válidos: {', '.join(sorted(ALLOWED_EXPORT_FORMATS))}",
        )

    with _JOBS_LOCK:
        job = JOBS.get(job_id)

    if not job or not job.result:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' não encontrado ou não finalizado.")

    result = job.result
    base_name = Path(result.metadata.filename).stem or "transcricao"
    export_filename = f"{base_name}.{fmt_lower}"

    export_dir = Path(tempfile.gettempdir()) / "estagiaudio_exports" / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    out_file = export_dir / export_filename

    if fmt_lower == "json":
        export_json(result, out_file)
        media_type = "application/json"
    elif fmt_lower == "txt":
        export_txt(result, out_file)
        media_type = "text/plain; charset=utf-8"
    elif fmt_lower == "docx":
        export_docx(result, out_file)
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif fmt_lower == "pdf":
        export_pdf(result, out_file)
        media_type = "application/pdf"
    else:
        raise HTTPException(status_code=404, detail="Formato inválido.")

    quoted_filename = urllib.parse.quote(export_filename)
    ascii_fallback = export_filename.encode("ascii", "ignore").decode("ascii") or f"transcricao.{fmt_lower}"
    return FileResponse(
        path=str(out_file),
        media_type=media_type,
        filename=export_filename,
        headers={
            "Content-Disposition": f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{quoted_filename}'
        },
    )


@app.get("/api/audio/{job_id}")
def api_stream_audio(job_id: str, request: Request):
    """
    Streams media file with full HTTP 206 Partial Content (Byte-range) support.
    """
    with _JOBS_LOCK:
        job = JOBS.get(job_id)

    if not job or not job.audio_path or not job.audio_path.exists():
        raise HTTPException(status_code=404, detail="Arquivo de áudio não encontrado.")

    file_path = job.audio_path
    file_size = file_path.stat().st_size

    # Infer media type
    ext = file_path.suffix.lower()
    media_type_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".opus": "audio/opus",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".mp4": "video/mp4",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
    }
    media_type = media_type_map.get(ext, "application/octet-stream")

    range_header = request.headers.get("Range") or request.headers.get("range")

    # If no Range header, return full file with 200 OK
    if not range_header:
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    # Parse Range Header: bytes=start-end, bytes=start-, or bytes=-suffix
    range_match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not range_match:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    start_str, end_str = range_match.groups()

    if start_str and end_str:
        start = int(start_str)
        end = int(end_str)
    elif start_str and not end_str:
        start = int(start_str)
        end = file_size - 1
    elif not start_str and end_str:
        suffix = int(end_str)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    # Range boundary validation
    if start < 0 or start >= file_size or end < start or end >= file_size:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    chunk_length = end - start + 1

    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_data = f.read(chunk_length)

    return Response(
        content=chunk_data,
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(chunk_data)),
        },
    )
