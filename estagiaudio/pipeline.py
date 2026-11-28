"""
estagiaudio.pipeline
~~~~~~~~~~~~~~~~~~~~
Shared transcription pipeline orchestrating ingestion, Whisper STT,
offline speaker diarization, temporal alignment, and multi-format export.
"""

import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from estagiaudio.alignment.aligner import build_transcription_result
from estagiaudio.audio.converter import convert_to_wav, ingest_media
from estagiaudio.audio.probe import probe_media
from estagiaudio.diarization.cluster import OfflineDiarizer
from estagiaudio.export.dispatcher import (
    expand_export_formats,
    export_transcription,
    save_with_lock_fallback,
)
from estagiaudio.models import TranscriptionMetadata, TranscriptionResult
from estagiaudio.transcription.engine import FasterWhisperTranscriber


def transcribe_media_file(
    file_path: Path,
    work_dir: Path,
    job_id: str,
    model_size: str = "base",
    speakers: Optional[int] = None,
    language: str = "pt",
    device: Optional[str] = None,
    wav_name: Optional[str] = None,
    on_progress: Optional[Callable[[str, float], None]] = None,
    on_wav_ready: Optional[Callable[[Path], None]] = None,
    verbose: bool = False,
) -> TranscriptionResult:
    """
    Runs the full ingestion -> STT -> diarization -> alignment pipeline
    and returns a populated TranscriptionResult.
    """
    if verbose:
        print(f"\n[1/5] Ingestão & Conversão de Áudio: {file_path.name}")

    work_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = ""

    # 1. Ingestion & WAV Normalization
    try:
        ingestion = ingest_media(file_path, output_dir=work_dir, job_id=job_id)
        wav_path = Path(ingestion.wav_path)
        meta_probe = ingestion.metadata
        formatted_dur = ingestion.formatted_duration
        source_sha256 = getattr(ingestion, "source_sha256", "")
    except Exception:
        wav_filename = wav_name or f"{job_id}_norm.wav"
        wav_path = work_dir / wav_filename
        convert_to_wav(file_path, wav_path)
        meta_probe = probe_media(file_path)
        dur_secs = meta_probe.duration_seconds
        hrs = int(dur_secs // 3600)
        mins = int((dur_secs % 3600) // 60)
        secs = int(dur_secs % 60)
        formatted_dur = f"{hrs:02d}:{mins:02d}:{secs:02d}"

    if on_wav_ready is not None:
        on_wav_ready(wav_path)

    if verbose:
        dev_label = device if device is not None else "auto"
        print(f"[2/5] Transcrição Whisper ({model_size}) no dispositivo {dev_label}...")
    if on_progress is not None:
        on_progress("Transcrevendo fala com Whisper...", 40.0)

    # 2. Speech-to-Text Transcription
    transcriber = (
        FasterWhisperTranscriber(model_size=model_size)
        if device is None
        else FasterWhisperTranscriber(model_size=model_size, device=device)
    )
    lang_arg = None if language in ["auto", None] else language
    words, raw_text, stt_meta = transcriber.transcribe(
        wav_path,
        language=lang_arg,
        word_timestamps=True,
    )

    if verbose:
        spk_mode = f"fixo ({speakers})" if speakers and speakers > 0 else "automático"
        print(f"[3/5] Diarização offline de locutores (modo {spk_mode})...")
    if on_progress is not None:
        on_progress("Identificando e separando locutores...", 75.0)

    # 3. Offline Diarization
    diarizer = OfflineDiarizer()
    spk_count = speakers if (speakers and speakers > 0) else None
    diar_segments = diarizer.diarize(wav_path, num_speakers=spk_count)

    if verbose:
        print("[4/5] Alinhamento temporal e formatação de minutagem...")
    if on_progress is not None:
        on_progress("Alinhando palavras e formatando minutagem...", 90.0)

    # 4. Alignment & Minutagem Consolidation
    transcription_meta = TranscriptionMetadata(
        filename=file_path.name,
        duration_seconds=meta_probe.duration_seconds,
        formatted_duration=formatted_dur,
        language=getattr(stt_meta, "language", language) or language,
        model_size=model_size,
        speakers_detected=len(set(s.speaker for s in diar_segments)) if diar_segments else 1,
        transcribed_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        source_sha256=source_sha256,
        file_size_bytes=(
            meta_probe.file_size_bytes
            if hasattr(meta_probe, "file_size_bytes")
            else file_path.stat().st_size
        ),
        word_count=len(words),
    )

    return build_transcription_result(
        job_id=job_id,
        metadata=transcription_meta,
        words=words,
        speaker_segments=diar_segments,
        raw_text=raw_text,
    )


def process_and_export_file(
    file_path: Path,
    model_size: str,
    speakers: Optional[int],
    language: str,
    output_dir: Path,
    formats: Sequence[str],
    device: Optional[str] = "cpu",
    verbose: bool = False,
) -> bool:
    """
    Processes a single media file in an isolated temporary directory and exports
    the requested document formats to output_dir.
    """
    job_id = str(uuid.uuid4())
    temp_dir = Path(tempfile.gettempdir()) / "estagiaudio_cli" / job_id
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = transcribe_media_file(
            file_path=file_path,
            work_dir=temp_dir,
            job_id=job_id,
            model_size=model_size,
            speakers=speakers,
            language=language,
            device=device,
            wav_name=f"{file_path.stem}_norm.wav",
            verbose=verbose,
        )

        if verbose:
            print(f"[5/5] Exportação de documentos para: {output_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)
        base_name = file_path.stem
        expanded_formats = expand_export_formats(formats)

        for fmt in expanded_formats:
            out_file = output_dir / f"{base_name}.{fmt}"
            try:
                def _on_fallback(_orig: Path, fb: Path) -> None:
                    if verbose:
                        print(f"  [AVISO] '{_orig.name}' estava aberto em outro aplicativo. Salvo como: {fb.name}")

                _, final_path, used_fallback = save_with_lock_fallback(
                    lambda p, _fmt=fmt: export_transcription(result, p, _fmt),
                    out_file,
                    on_fallback=_on_fallback,
                )
                if verbose and not used_fallback:
                    print(f"  [OK] Gerado: {final_path.name}")
            except Exception as inner_e:
                print(f"  [AVISO] Falha ao gravar '{out_file.name}' (arquivo em uso): {inner_e}", file=sys.stderr)

        print(f"\n[OK] Concluido com sucesso: {file_path.name} -> {len(result.dialogue)} blocos de fala, {len(result.speakers)} locutores.")
        return True

    except Exception as exc:
        print(f"\n[ERRO] Falha ao processar '{file_path.name}': {exc}", file=sys.stderr)
        return False
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
