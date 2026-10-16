"""
estagiaudio.audio.probe
~~~~~~~~~~~~~~~~~~~~~~~
Media validation and FFprobe metadata extraction.
Validates file headers (magic bytes) and extracts AudioMetadata via FFprobe.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set, Union

from estagiaudio.models import AudioMetadata
from estagiaudio.audio.exceptions import (
    AudioProcessingError,
    CorruptedFileError,
    CorruptedMediaError,
    EmptyFileError,
    FFmpegExecutionError,
    FFmpegNotFoundError,
    InvalidAudioDurationError,
    MissingAudioStreamError,
    NoAudioStreamError,
    UnsupportedFormatError,
)

# Canonical supported media extensions
SUPPORTED_EXTENSIONS: Set[str] = {
    ".opus", ".ogg", ".oga", ".mp3", ".wav", ".wave",
    ".m4a", ".aac", ".mp4", ".mkv", ".webm"
}
ALLOWED_EXTENSIONS = SUPPORTED_EXTENSIONS


def get_ffprobe_executable() -> str:
    """
    Resolves the ffprobe binary with multi-tiered resolution:
    1. ESTAGIAUDIO_FFPROBE_PATH environment variable
    2. System PATH via shutil.which
    3. Adjacent to ESTAGIAUDIO_FFMPEG_PATH
    4. Common Windows installation locations (WinGet, Chocolatey, Scoop, Program Files)
    """
    # 1. Environment variable override
    custom = os.environ.get("ESTAGIAUDIO_FFPROBE_PATH")
    if custom and Path(custom).is_file():
        return str(Path(custom).resolve())

    # 2. System PATH
    found = shutil.which("ffprobe")
    if found:
        return str(Path(found).resolve())

    # 3. Sibling to custom ffmpeg
    ffmpeg_custom = os.environ.get("ESTAGIAUDIO_FFMPEG_PATH")
    if ffmpeg_custom:
        adj = Path(ffmpeg_custom).parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if adj.is_file():
            return str(adj.resolve())

    # 4. Known Windows locations
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
            Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "ffmpeg" / "bin",
            Path(os.environ.get("ProgramData", "C:\\ProgramData")) / "chocolatey" / "bin",
            Path(os.environ.get("USERPROFILE", "")) / "scoop" / "shims",
            Path("C:\\ffmpeg\\bin"),
        ]
        exe_name = "ffprobe.exe"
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

    raise FFmpegNotFoundError("ffprobe")


class InvalidHeaderSignatureError(UnsupportedFormatError, CorruptedMediaError):
    """Raised when a file has a supported extension but corrupted/mismatched magic byte signature."""

    def __init__(self, message: str, supported_formats=None):
        UnsupportedFormatError.__init__(self, message, supported_formats)


def check_magic_bytes(header: Union[bytes, str, Path], ext: Optional[str] = None) -> bool:
    """
    Validate header magic bytes for a given file extension or file path.
    Accepts either (header_bytes, ext) or a single file_path (Path | str).
    Returns True if header matches expected magic bytes for the media format.
    """
    if isinstance(header, (str, Path)) and ext is None:
        path = Path(header)
        if not path.exists() or not path.is_file():
            return False
        ext_lower = path.suffix.lower()
        try:
            with open(path, "rb") as f:
                header_bytes = f.read(64)
        except Exception:
            return False
    else:
        header_bytes = header if isinstance(header, bytes) else bytes(str(header), "utf-8")
        ext_lower = (ext or "").lower()

    if len(header_bytes) < 4:
        return False

    # Ogg / Opus
    if ext_lower in {".opus", ".ogg", ".oga"}:
        return header_bytes.startswith(b"OggS")

    # WAV
    if ext_lower in {".wav", ".wave"}:
        return (
            (header_bytes.startswith(b"RIFF") or header_bytes.startswith(b"RIFX"))
            and len(header_bytes) >= 12
            and header_bytes[8:12] == b"WAVE"
        )

    # MP3: ID3 tag or raw frame sync (0xFF 0xEx / 0xFx)
    if ext_lower == ".mp3":
        if header_bytes.startswith(b"ID3"):
            return True
        if len(header_bytes) >= 2 and header_bytes[0] == 0xFF and (header_bytes[1] & 0xE0) == 0xE0:
            return True
        return False

    # M4A / MP4: ISOBMFF ftyp box at bytes 4..7
    if ext_lower in {".m4a", ".mp4"}:
        return len(header_bytes) >= 8 and header_bytes[4:8] == b"ftyp"

    # MKV / WebM: EBML header 0x1A 0x45 0xDF 0xA3
    if ext_lower in {".mkv", ".webm"}:
        return header_bytes.startswith(b"\x1a\x45\xdf\xa3")

    # AAC: ADTS sync (0xFF 0xFx) or ADIF
    if ext_lower == ".aac":
        if header_bytes.startswith(b"ADIF"):
            return True
        if len(header_bytes) >= 2 and header_bytes[0] == 0xFF and (header_bytes[1] & 0xF0) == 0xF0:
            return True
        return False

    return False


def validate_magic_bytes(file_path: Union[str, Path]) -> bool:
    """
    Validates file existence, extension, non-empty size, and magic byte signature.
    Raises UnsupportedFormatError, CorruptedMediaError, or AudioProcessingError on failure.
    """
    path = Path(file_path).resolve()
    if not path.exists() or not path.is_file():
        raise AudioProcessingError(f"File does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(ext, sorted(SUPPORTED_EXTENSIONS))

    size = path.stat().st_size
    if size == 0:
        raise EmptyFileError(str(path))

    try:
        with open(path, "rb") as f:
            header = f.read(64)
    except Exception as exc:
        raise AudioProcessingError(f"Failed to read file header for '{path.name}': {exc}") from exc

    if len(header) < 4:
        raise CorruptedMediaError(str(path), "File header is truncated (< 4 bytes)")

    if not check_magic_bytes(header, ext):
        raise InvalidHeaderSignatureError(
            f"File '{path.name}' has extension '{ext}' but header does not match expected format signature",
            sorted(SUPPORTED_EXTENSIONS)
        )

    return True


# Alias for validate_magic_bytes
validate_media_file = validate_magic_bytes


def run_ffprobe_json(file_path: Path) -> Dict[str, Any]:
    """Execute FFprobe subprocess and return parsed JSON dictionary."""
    ffprobe_bin = get_ffprobe_executable()

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-hide_banner",
        "-show_entries",
        "stream=index,codec_type,codec_name,sample_rate,channels,duration,bit_rate,disposition:"
        "format=duration,size,format_name,bit_rate",
        "-of", "json",
        str(file_path)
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
            timeout=30,
            check=False,
            **extra_flags
        )
    except subprocess.TimeoutExpired as exc:
        raise CorruptedMediaError(str(file_path), "FFprobe timed out while inspecting media") from exc
    except FFmpegNotFoundError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to execute FFprobe: {exc}") from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or f"FFprobe exited with code {proc.returncode}"
        raise CorruptedMediaError(str(file_path), f"FFprobe inspection failed: {err_msg}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CorruptedMediaError(str(file_path), f"FFprobe returned invalid JSON: {exc}") from exc

    return data


def parse_audio_metadata(data: Dict[str, Any], file_path: Path) -> AudioMetadata:
    """Parse FFprobe JSON dictionary into validated AudioMetadata model."""
    streams = data.get("streams", [])
    format_info = data.get("format", {})

    audio_stream = None
    is_video = False

    for s in streams:
        c_type = s.get("codec_type")
        if c_type == "audio" and audio_stream is None:
            audio_stream = s
        elif c_type == "video":
            disp = s.get("disposition", {})
            if not disp.get("attached_pic", 0):
                is_video = True

    if audio_stream is None:
        raise NoAudioStreamError(str(file_path), has_video=is_video)

    # Resolve duration
    duration: Optional[float] = None
    raw_dur = audio_stream.get("duration") or format_info.get("duration")
    if raw_dur and raw_dur != "N/A":
        try:
            duration = float(raw_dur)
        except ValueError:
            duration = None

    # Bitrate fallback
    if duration is None or duration <= 0.0:
        bit_rate_str = audio_stream.get("bit_rate") or format_info.get("bit_rate")
        size_str = format_info.get("size")
        if bit_rate_str and size_str:
            try:
                br = float(bit_rate_str)
                sz = float(size_str)
                if br > 0:
                    duration = (sz * 8.0) / br
            except ValueError:
                pass

    if duration is None or duration <= 0.0:
        raise InvalidAudioDurationError(str(file_path), duration or 0.0)

    try:
        sample_rate = int(audio_stream.get("sample_rate", 16000))
    except (ValueError, TypeError):
        sample_rate = 16000

    try:
        channels = int(audio_stream.get("channels", 1))
    except (ValueError, TypeError):
        channels = 1

    if sample_rate <= 0 or channels <= 0:
        raise CorruptedMediaError(
            str(file_path),
            f"Invalid audio stream parameters (sample_rate={sample_rate}, channels={channels})"
        )

    codec = audio_stream.get("codec_name", "unknown")

    bit_rate = None
    raw_br = audio_stream.get("bit_rate") or format_info.get("bit_rate")
    if raw_br:
        try:
            bit_rate = int(raw_br)
        except ValueError:
            bit_rate = None

    try:
        file_size = int(format_info.get("size") or file_path.stat().st_size)
    except (ValueError, TypeError, OSError):
        file_size = file_path.stat().st_size

    format_name = format_info.get("format_name")

    return AudioMetadata(
        duration_seconds=duration,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
        file_size_bytes=file_size,
        is_video=is_video,
        format_name=format_name,
        bit_rate=bit_rate,
    )


def probe_media(file_path: Union[str, Path]) -> AudioMetadata:
    """
    Inspects media file via pre-flight magic byte check and FFprobe.
    Returns validated AudioMetadata.
    """
    path = Path(file_path).resolve()
    validate_magic_bytes(path)
    data = run_ffprobe_json(path)
    return parse_audio_metadata(data, path)
