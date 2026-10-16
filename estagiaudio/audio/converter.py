"""
estagiaudio.audio.converter
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Converts any supported audio or video file into 16kHz mono 16-bit PCM WAV using local FFmpeg.
Provides high-level ingestion pipeline returning IngestionResult.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

from estagiaudio.models import AudioMetadata, IngestionResult
from estagiaudio.audio.exceptions import (
    AudioConversionError,
    AudioProcessingError,
    ConversionTimeoutError,
    CorruptedMediaError,
    FFmpegNotFoundError,
    UnsupportedFormatError,
)
from estagiaudio.audio.probe import probe_media, validate_magic_bytes


def get_ffmpeg_executable() -> str:
    """
    Resolves the ffmpeg binary with multi-tiered resolution:
    1. ESTAGIAUDIO_FFMPEG_PATH environment variable
    2. System PATH via shutil.which
    3. Common Windows installation locations (WinGet, Chocolatey, Scoop, Program Files)
    """
    # 1. Environment variable override
    custom = os.environ.get("ESTAGIAUDIO_FFMPEG_PATH")
    if custom and Path(custom).is_file():
        return str(Path(custom).resolve())

    # 2. System PATH
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).resolve())

    # 3. Known Windows locations
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
            Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "ffmpeg" / "bin",
            Path(os.environ.get("ProgramData", "C:\\ProgramData")) / "chocolatey" / "bin",
            Path(os.environ.get("USERPROFILE", "")) / "scoop" / "shims",
            Path("C:\\ffmpeg\\bin"),
        ]
        exe_name = "ffmpeg.exe"
        for candidate_dir in candidates:
            if candidate_dir.is_dir():
                direct_match = candidate_dir / exe_name
                if direct_match.is_file():
                    return str(direct_match.resolve())
                try:
                    for matched in candidate_dir.glob(f"**/{exe_name}"):
                        if matched.is_file():
                            return str(matched.resolve())
                except Exception:
                    pass

    raise FFmpegNotFoundError("ffmpeg")


def format_duration(seconds: float) -> str:
    """Formats duration in seconds into HH:MM:SS format."""
    total_sec = max(0, int(round(seconds)))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def convert_to_wav(
    input_path: Union[str, Path],
    output_wav_path: Union[str, Path],
    timeout_sec: int = 300
) -> Path:
    """
    Converts any audio or video file to 16kHz mono 16-bit linear PCM WAV.

    Parameters:
        input_path: Source media path.
        output_wav_path: Destination WAV path.
        timeout_sec: Maximum execution time in seconds.

    Returns:
        Path to the generated WAV file.
    """
    in_path = Path(input_path).resolve()
    out_path = Path(output_wav_path).resolve()

    if not in_path.exists():
        raise AudioProcessingError(f"Input file not found: {in_path}")

    if not in_path.is_file():
        raise AudioProcessingError(f"Input path is not a regular file: {in_path}")

    # Pre-flight validate magic bytes
    validate_magic_bytes(in_path)

    ffmpeg_bin = get_ffmpeg_executable()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(in_path),
        "-vn",
        "-sn",
        "-dn",
        "-c:a", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(out_path)
    ]

    extra_flags: Dict[str, Any] = {}
    if sys.platform == "win32":
        extra_flags["creationflags"] = 0x08000000  # CREATE_NO_WINDOW

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
            **extra_flags
        )
    except subprocess.TimeoutExpired as exc:
        raise ConversionTimeoutError(
            f"FFmpeg conversion timed out after {timeout_sec} seconds for '{in_path.name}'"
        ) from exc
    except FFmpegNotFoundError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to launch FFmpeg: {exc}") from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or f"FFmpeg exited with code {proc.returncode}"
        raise CorruptedMediaError(str(in_path), f"Conversion failed: {err_msg}")

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise CorruptedMediaError(str(out_path), "Generated WAV file is missing or 0 bytes")

    return out_path


def compute_sha256(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
    """
    Computes SHA-256 hash (64 hex characters) of a file reading in chunks.
    """
    import hashlib
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha.update(chunk)
    return sha.hexdigest()


def ingest_media(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    job_id: Optional[str] = None,
    timeout_sec: int = 300
) -> IngestionResult:
    """
    High-level ingestion pipeline for Milestone 1:
    1. Probes original media metadata.
    2. Calculates cryptographic SHA-256 hash of original media.
    3. Converts to normalized 16kHz mono WAV.
    4. Returns structured IngestionResult.
    """
    import uuid
    if not job_id:
        job_id = str(uuid.uuid4())

    in_path = Path(input_path).resolve()
    out_target = Path(output_dir).resolve()
    if out_target.suffix.lower() == ".wav":
        out_target.parent.mkdir(parents=True, exist_ok=True)
        wav_path = out_target
    else:
        out_target.mkdir(parents=True, exist_ok=True)
        wav_path = out_target / f"{job_id}_16k.wav"

    metadata = probe_media(in_path)
    source_sha256 = compute_sha256(in_path)

    convert_to_wav(in_path, wav_path, timeout_sec=timeout_sec)

    return IngestionResult(
        job_id=job_id,
        original_path=in_path,
        wav_path=wav_path,
        metadata=metadata,
        formatted_duration=format_duration(metadata.duration_seconds),
        source_sha256=source_sha256,
    )


# Backwards-compatible alias for ingestion pipeline
ingest_audio = ingest_media

