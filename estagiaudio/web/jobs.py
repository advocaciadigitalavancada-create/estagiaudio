"""
estagiaudio.web.jobs
~~~~~~~~~~~~~~~~~~~~
In-memory job registry and domain mutations for Web transcription jobs.
"""

import html
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from estagiaudio.alignment.aligner import SpeechAligner
from estagiaudio.models import TranscriptionResult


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


def get_job(job_id: str) -> Optional[JobRecord]:
    """Fetches a JobRecord by ID in a thread-safe manner."""
    with _JOBS_LOCK:
        return JOBS.get(job_id)


def rename_speaker_in_job(job: JobRecord, old_name: str, new_name: str) -> TranscriptionResult:
    """Renames a speaker across speakers and dialogue blocks, recalculating stats."""
    if not job.result:
        raise ValueError("O job ainda não possui resultado de transcrição.")

    cleaned_name = new_name.strip() or old_name
    sanitized_name = html.escape(cleaned_name)
    result = job.result

    for spk in result.speakers:
        if spk.speaker == old_name:
            spk.speaker = sanitized_name

    for block in result.dialogue:
        if block.speaker == old_name:
            block.speaker = sanitized_name

    aligner = SpeechAligner()
    result.speakers = aligner.calculate_speaker_stats(result.dialogue)
    result.metadata.speakers_detected = max(1, len(result.speakers)) if result.dialogue else 0
    return result


def edit_block_in_job(
    job: JobRecord,
    block_index: int,
    new_text: Optional[str] = None,
    new_speaker: Optional[str] = None,
) -> TranscriptionResult:
    """Edits a single dialogue block's text and/or speaker and recalculates stats/raw_text."""
    if not job.result:
        raise ValueError("O job ainda não possui resultado de transcrição.")

    result = job.result
    if block_index < 0 or block_index >= len(result.dialogue):
        raise IndexError(f"Índice de bloco inválido: {block_index}.")

    target_block = result.dialogue[block_index]

    if new_text is not None:
        cleaned_text = new_text.strip()
        if cleaned_text:
            target_block.text = html.escape(cleaned_text)

    if new_speaker is not None:
        cleaned_spk = new_speaker.strip()
        if cleaned_spk:
            target_block.speaker = html.escape(cleaned_spk)

    aligner = SpeechAligner()
    result.speakers = aligner.calculate_speaker_stats(result.dialogue)
    result.metadata.speakers_detected = max(1, len(result.speakers)) if result.dialogue else 0
    result.raw_text = " ".join(b.text for b in result.dialogue if b.text).strip()
    return result
