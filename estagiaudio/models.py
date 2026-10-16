"""
estagiaudio.models
~~~~~~~~~~~~~~~~~~
Core Pydantic v2 data models and schemas for Estagiaúdio.
Defines media metadata, word timestamps, speaker stats, dialogue blocks,
and complete transcription results.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AudioMetadata(BaseModel):
    """
    Metadata probed from an input audio or video file.
    Compatible with dataclass-style attribute access and Pydantic validation.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    duration_seconds: float = Field(..., ge=0.0, description="Duration of the media in seconds")
    sample_rate: int = Field(..., ge=0, description="Sample rate in Hz (e.g. 16000, 44100, 48000)")
    channels: int = Field(..., ge=0, description="Number of audio channels (1=mono, 2=stereo)")
    codec: str = Field(..., description="Audio codec name (e.g. pcm_s16le, opus, mp3, aac)")
    file_size_bytes: int = Field(..., ge=0, description="Size of the file on disk in bytes")
    is_video: bool = Field(default=False, description="True if media contains video streams")
    format_name: Optional[str] = Field(default=None, description="Container format name (e.g. wav, ogg, mp4)")
    bit_rate: Optional[int] = Field(default=None, description="Audio bit rate in bps")

    @field_validator("duration_seconds")
    @classmethod
    def round_duration(cls, v: float) -> float:
        return round(max(0.0, float(v)), 3)


class WordTimestamp(BaseModel):
    """
    Word-level timestamp produced by Whisper STT.
    """
    model_config = ConfigDict(populate_by_name=True)

    word: str = Field(..., description="Transcribed word token (stripped of surrounding spaces)")
    original: str = Field(..., description="Original word token with punctuation and spacing")
    start: float = Field(..., ge=0.0, description="Start timestamp in seconds")
    end: float = Field(..., ge=0.0, description="End timestamp in seconds")
    probability: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score (0.0 to 1.0)")

    @field_validator("start", "end")
    @classmethod
    def round_timestamps(cls, v: float) -> float:
        return round(max(0.0, float(v)), 3)

    @model_validator(mode="after")
    def validate_time_order(self) -> "WordTimestamp":
        if self.end < self.start:
            # Enforce non-negative duration
            self.end = self.start
        return self


class DialogueBlock(BaseModel):
    """
    Contiguous speech segment by a single speaker with minutagem timestamps.
    """
    model_config = ConfigDict(populate_by_name=True)

    speaker: str = Field(..., description="Speaker identifier (e.g. 'Locutor 1', 'Carlos')")
    start: float = Field(..., ge=0.0, description="Start timestamp in seconds")
    end: float = Field(..., ge=0.0, description="End timestamp in seconds")
    timestamp_display: str = Field(..., description="Formatted timestamp interval '[HH:MM:SS - HH:MM:SS]'")
    text: str = Field(..., description="Full spoken text in this block")
    words: List[WordTimestamp] = Field(default_factory=list, description="List of constituent word tokens")

    @field_validator("start", "end")
    @classmethod
    def round_block_timestamps(cls, v: float) -> float:
        return round(max(0.0, float(v)), 3)


class SpeakerStats(BaseModel):
    """
    Aggregated statistics for a speaker in the recording.
    """
    model_config = ConfigDict(populate_by_name=True)

    speaker: str = Field(..., description="Speaker identifier (e.g. 'Locutor 1')")
    turn_count: int = Field(default=0, ge=0, description="Number of dialogue turns")
    total_speech_time: float = Field(default=0.0, ge=0.0, description="Total speech duration in seconds")
    percentage_speech: float = Field(default=0.0, ge=0.0, le=100.0, description="Percentage of total dialogue time (0-100%)")

    @field_validator("total_speech_time")
    @classmethod
    def round_speech_time(cls, v: float) -> float:
        return round(max(0.0, float(v)), 3)

    @field_validator("percentage_speech", mode="before")
    @classmethod
    def round_percentage(cls, v: Any) -> float:
        return round(max(0.0, min(100.0, float(v))), 2)


class TranscriptionMetadata(BaseModel):
    """
    Metadata describing the overall transcription job.
    """
    model_config = ConfigDict(populate_by_name=True)

    filename: str = Field(..., description="Original uploaded filename")
    duration_seconds: float = Field(..., ge=0.0, description="Total audio duration in seconds")
    formatted_duration: str = Field(..., description="Formatted audio duration (e.g. '00:04:32' or '04:32')")
    language: str = Field(default="pt", description="Spoken language code (e.g. 'pt', 'en')")
    model_size: str = Field(default="base", description="Whisper model size used (e.g. 'tiny', 'base', 'small', 'medium', 'large-v3')")
    speakers_detected: int = Field(default=1, ge=0, description="Number of distinct speakers identified")
    transcribed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of transcription completion"
    )
    source_sha256: str = Field(
        default="",
        description="SHA-256 hash (64 hex chars) of the original source media file"
    )
    file_size_bytes: int = Field(
        default=0,
        ge=0,
        description="Size of the source media file in bytes"
    )
    word_count: int = Field(
        default=0,
        ge=0,
        description="Total word count in transcription"
    )
    legal_notice: str = Field(
        default=(
            "Nos termos do art. 405, § 2º, do CPP, o registro fonográfico/audiovisual "
            "constitui a fonte primária e fidedigna do ato processual. A presente transcrição "
            "automatizada com minutagem serve como índice de localização e suporte à consulta "
            "dos atos gravados."
        ),
        description="Nota de conformidade legal inclusa nos relatórios"
    )


class TranscriptionResult(BaseModel):
    """
    Complete output container for a transcription and diarization job.
    Directly consumed by Document Exporters (.docx, .pdf, .txt, .json) and Web UI.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    job_id: str = Field(..., description="Unique job identifier (UUID4 or hex string)")
    metadata: TranscriptionMetadata = Field(..., description="Transcription run metadata")
    speakers: List[SpeakerStats] = Field(default_factory=list, description="Summary stats per speaker")
    dialogue: List[DialogueBlock] = Field(default_factory=list, description="Ordered dialogue blocks with timestamps")
    words: List[WordTimestamp] = Field(default_factory=list, description="Flat list of all word timestamps")
    raw_text: str = Field(default="", description="Full plain text transcript")

    def to_json_dict(self) -> Dict[str, Any]:
        """Export as a JSON-compliant dictionary."""
        return self.model_dump(mode="json")

    def to_json_str(self, indent: int = 2) -> str:
        """Export as formatted JSON string."""
        return self.model_dump_json(indent=indent)


class IngestionResult(BaseModel):
    """
    Result of the Milestone 1 audio ingestion and conversion pipeline.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    job_id: str = Field(default="", description="Unique job identifier")
    original_path: Path = Field(default_factory=lambda: Path("audio.wav"), description="Path to original uploaded media")
    wav_path: Path = Field(..., description="Path to normalized 16kHz mono 16-bit WAV")
    metadata: AudioMetadata = Field(..., description="Probed audio metadata of original file")
    formatted_duration: str = Field(default="00:00:00", description="Formatted duration (HH:MM:SS)")
    source_sha256: str = Field(default="", description="SHA-256 hash of original source media file")
