"""
estagiaudio.web.app
~~~~~~~~~~~~~~~~~~~
FastAPI REST API & Delivery Server for Estagiaúdio.
Provides local web interface, background transcription job management,
real-time speaker renaming, multi-format export downloads,
and HTTP 206 Partial Content audio streaming.
100% offline with zero external network dependencies.
"""

import tempfile
import urllib.parse
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from estagiaudio.constants import EXPORT_MIME_TYPES, SUPPORTED_EXPORT_FORMATS, SUPPORTED_MEDIA_EXTS
from estagiaudio.export.dispatcher import export_transcription
from estagiaudio.pipeline import transcribe_media_file
from estagiaudio.web.jobs import (
    JOBS,
    _JOBS_LOCK,
    JobRecord,
    edit_block_in_job,
    get_job,
    rename_speaker_in_job,
)
from estagiaudio.web.schemas import EditDialogueBlockRequest, RenameSpeakerRequest
from estagiaudio.web.streaming import build_audio_stream_response

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

ALLOWED_EXTENSIONS = SUPPORTED_MEDIA_EXTS
ALLOWED_EXPORT_FORMATS = SUPPORTED_EXPORT_FORMATS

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

    def _on_progress(stage: str, pct: float) -> None:
        with _JOBS_LOCK:
            job.stage = stage
            job.progress = pct

    def _on_wav_ready(wav_path: Path) -> None:
        with _JOBS_LOCK:
            job.audio_path = wav_path

    try:
        final_result = transcribe_media_file(
            file_path=file_path,
            work_dir=file_path.parent,
            job_id=job_id,
            model_size=model_size,
            speakers=speakers,
            language=language,
            device=None,
            wav_name=f"{job_id}_norm.wav",
            on_progress=_on_progress,
            on_wav_ready=_on_wav_ready,
            verbose=False,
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
    """Accepts media file upload and initiates offline transcription job."""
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

    safe_filename = Path(file.filename).name or f"upload_{job_id}{ext}"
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
    """Returns polling status and full transcription result for a given job."""
    job = get_job(job_id)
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
    """Renames a speaker across dialogue blocks and speaker statistics."""
    job = get_job(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{req.job_id}' não encontrado.")
    if not job.result:
        raise HTTPException(status_code=400, detail="O job ainda não possui resultado de transcrição.")

    result = rename_speaker_in_job(job, old_name=req.old_name, new_name=req.new_name)
    return result.to_json_dict()


@app.post("/api/edit-block")
def api_edit_block(req: EditDialogueBlockRequest):
    """Edits the text and/or speaker of a single dialogue block."""
    job = get_job(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{req.job_id}' não encontrado.")
    if not job.result:
        raise HTTPException(status_code=400, detail="O job ainda não possui resultado de transcrição.")

    try:
        result = edit_block_in_job(
            job,
            block_index=req.block_index,
            new_text=req.new_text,
            new_speaker=req.new_speaker,
        )
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result.to_json_dict()


@app.get("/api/export/{job_id}/{fmt}")
def api_export_document(job_id: str, fmt: str):
    """Generates and downloads the transcription in DOCX, PDF, TXT, or JSON format."""
    fmt_lower = fmt.lower().strip()
    if fmt_lower not in ALLOWED_EXPORT_FORMATS:
        raise HTTPException(
            status_code=404,
            detail=f"Formato '{fmt}' não suportado. Formatos válidos: {', '.join(sorted(ALLOWED_EXPORT_FORMATS))}",
        )

    job = get_job(job_id)
    if not job or not job.result:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' não encontrado ou não finalizado.")

    result = job.result
    base_name = Path(result.metadata.filename).stem or "transcricao"
    export_filename = f"{base_name}.{fmt_lower}"

    export_dir = Path(tempfile.gettempdir()) / "estagiaudio_exports" / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    out_file = export_dir / export_filename

    export_transcription(result, out_file, fmt_lower)
    media_type = EXPORT_MIME_TYPES[fmt_lower]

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
    """Streams media file with full HTTP 206 Partial Content (Byte-range) support."""
    job = get_job(job_id)
    if not job or not job.audio_path or not job.audio_path.exists():
        raise HTTPException(status_code=404, detail="Arquivo de áudio não encontrado.")

    range_header = request.headers.get("Range") or request.headers.get("range")
    return build_audio_stream_response(job.audio_path, range_header)
