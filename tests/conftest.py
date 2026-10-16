"""
Shared Test Harness and Fixtures for Estagiaudio Test Suite.

Features:
- Pure Python stdlib SyntheticAudioGenerator (WAV 16kHz mono, multi-speaker frequencies: 440Hz, 880Hz, 1320Hz, etc.)
- MultiFormatMediaGenerator (.opus, .ogg, .mp3, .wav, .m4a, .aac, .mp4, .mkv, .webm)
- Fast, offline MockWhisperModel, MockSegment, MockWord, MockTranscriptionInfo stubs
- Standard fixtures: audio_generator, media_generator, sample_single_speaker_wav, sample_two_speaker_wav,
  sample_silent_wav, sample_micro_wav, parameterized_media_format, mock_whisper_engine, sample_transcription_result, temp_dir.
- Milestone 1 unit test fixtures: synthetic_wav, synthetic_stereo_wav, synthetic_mp3_audio, synthetic_opus_audio,
  synthetic_ogg_audio, synthetic_m4a_audio, synthetic_aac_audio, synthetic_mp4_video, synthetic_mkv_video,
  synthetic_webm_video, synthetic_silent_video.
"""

import io
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Safe pytest import
try:
    import pytest
except ImportError:
    class _MockPytest:
        def fixture(self, *args, **kwargs):
            def decorator(fn):
                return fn
            if len(args) == 1 and callable(args[0]):
                return args[0]
            return decorator

        def mark(self):
            pass

    pytest = _MockPytest()  # type: ignore


# ============================================================================
# Helper Functions
# ============================================================================

def _find_ffmpeg() -> str:
    """Find ffmpeg binary for test generation."""
    custom = os.environ.get("ESTAGIAUDIO_FFMPEG_PATH")
    if custom and Path(custom).is_file():
        return str(Path(custom).resolve())
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).resolve())
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
            Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "ffmpeg" / "bin",
            Path("C:\\ffmpeg\\bin"),
        ]
        for c in candidates:
            if c.is_dir():
                for m in c.glob("**/ffmpeg.exe"):
                    if m.is_file():
                        return str(m.resolve())
    return "ffmpeg"


def has_ffmpeg() -> bool:
    """Checks if FFmpeg binary is available on system PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# ============================================================================
# 1. Pure Python Standard Library Audio Synthesizer
# ============================================================================

class SyntheticAudioGenerator:
    """Pure Python offline audio signal and WAV generator using only stdlib."""

    DEFAULT_SPEAKER_FREQS = {
        "Locutor 1": 440.0,   # A4
        "Locutor 2": 880.0,   # A5
        "Locutor 3": 1320.0,  # E6
        "Locutor 4": 1760.0,  # A6
        "Locutor 5": 2200.0,  # C#7
        "Locutor 6": 2640.0,  # E7
        "Locutor 7": 3080.0,  # G7
        "Locutor 8": 3520.0,  # A7
        "Locutor 9": 3960.0,  # B7
        "Locutor 10": 4400.0, # C#8
    }

    @staticmethod
    def create_wav_pcm16(
        output_path: Union[str, Path],
        duration: float = 3.0,
        sample_rate: int = 16000,
        channels: int = 1,
        frequency: float = 440.0,
        amplitude: int = 16000,
        silence_start: Optional[float] = None,
        silence_duration: float = 0.0,
    ) -> Path:
        """Generates a standard uncompressed PCM 16-bit WAV file with single tone."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        num_samples = int(sample_rate * duration)
        silence_start_idx = int(sample_rate * silence_start) if silence_start is not None else -1
        silence_end_idx = silence_start_idx + int(sample_rate * silence_duration) if silence_start is not None else -1

        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)  # 16-bit = 2 bytes
            wav_file.setframerate(sample_rate)

            frames = bytearray()
            for i in range(num_samples):
                if silence_start_idx <= i < silence_end_idx:
                    val = 0
                else:
                    t = float(i) / float(sample_rate)
                    val = int(amplitude * math.sin(2.0 * math.pi * frequency * t))
                    val = max(-32768, min(32767, val))

                sample_bytes = struct.pack("<h", val)
                for _ in range(channels):
                    frames.extend(sample_bytes)

            wav_file.writeframes(frames)
        return output_path

    @staticmethod
    def create_multi_speaker_wav(
        output_path: Union[str, Path],
        turns: List[Tuple[float, float, str]],  # (start_sec, end_sec, speaker_id)
        total_duration: Optional[float] = None,
        sample_rate: int = 16000,
        channels: int = 1,
        amplitude: int = 16000,
    ) -> Tuple[Path, List[Dict[str, Any]]]:
        """
        Generates a multi-speaker audio file with alternating frequencies per speaker.
        Returns the output path and the ground truth speaker segments with timestamps.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if total_duration is None:
            total_duration = max((t[1] for t in turns), default=1.0)

        num_samples = int(sample_rate * total_duration)
        samples = [0] * num_samples
        fade_len = max(1, int(sample_rate * 0.01))  # 10ms fade ramp

        ground_truth_segments = []

        for start_sec, end_sec, speaker in turns:
            freq = SyntheticAudioGenerator.DEFAULT_SPEAKER_FREQS.get(
                speaker, 440.0 * (len(ground_truth_segments) + 1)
            )
            ground_truth_segments.append({
                "speaker": speaker,
                "start": float(start_sec),
                "end": float(end_sec),
                "frequency": freq,
            })

            start_idx = max(0, int(start_sec * sample_rate))
            end_idx = min(num_samples, int(end_sec * sample_rate))
            turn_len = end_idx - start_idx

            for i in range(turn_len):
                sample_idx = start_idx + i
                if sample_idx >= num_samples:
                    break

                t = float(i) / float(sample_rate)
                raw_val = math.sin(2.0 * math.pi * freq * t)

                # Linear window fade-in and fade-out
                window = 1.0
                if i < fade_len:
                    window = float(i) / float(fade_len)
                elif i > turn_len - fade_len:
                    window = float(turn_len - i) / float(fade_len)

                val = int(amplitude * raw_val * max(0.0, min(1.0, window)))
                samples[sample_idx] = max(-32768, min(32767, val))

        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)

            frames = bytearray()
            for val in samples:
                sample_bytes = struct.pack("<h", val)
                for _ in range(channels):
                    frames.extend(sample_bytes)
            wav_file.writeframes(frames)

        return output_path, ground_truth_segments

    @staticmethod
    def create_pure_silence_wav(
        output_path: Union[str, Path],
        duration: float = 5.0,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> Path:
        """Generates pure digital silence WAV (all zeros)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        num_samples = int(sample_rate * duration)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(b"\x00\x00" * num_samples * channels)
        return output_path

    @staticmethod
    def create_corrupted_wav(
        output_path: Union[str, Path],
        corruption_type: str = "bad_header",
    ) -> Path:
        """Generates various malformed media files for edge-case testing."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if corruption_type == "empty":
            output_path.write_bytes(b"")
        elif corruption_type == "text_as_audio":
            output_path.write_text("NOT_AN_AUDIO_FILE_JUST_PLAIN_TEXT", encoding="utf-8")
        elif corruption_type == "random_garbage":
            output_path.write_bytes(os.urandom(1024 * 16))
        elif corruption_type == "truncated_header":
            output_path.write_bytes(b"RIFF\x24\x08\x00\x00WAVEfmt \x10\x00\x00\x00")
        elif corruption_type == "oversized_declared_chunk":
            header = bytearray(b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x98\x05")
            header.extend(b"\x00" * 32)
            output_path.write_bytes(header)
        else:
            raise ValueError(f"Unknown corruption type: {corruption_type}")

        return output_path


# ============================================================================
# 2. Multi-Format Media Generator
# ============================================================================

class MultiFormatMediaGenerator:
    """Generates audio and video files in all 9 supported formats."""

    FORMAT_ENCODING_ARGS = {
        ".mp3": ["-c:a", "libmp3lame", "-b:a", "128k"],
        ".opus": ["-c:a", "libopus", "-b:a", "64k"],
        ".ogg": ["-c:a", "libvorbis", "-q:a", "4"],
        ".m4a": ["-c:a", "aac", "-b:a", "128k"],
        ".aac": ["-c:a", "aac", "-b:a", "128k", "-f", "adts"],
    }

    @classmethod
    def create_media_file(
        cls,
        output_path: Union[str, Path],
        duration: float = 3.0,
        turns: Optional[List[Tuple[float, float, str]]] = None,
        is_video: bool = False,
    ) -> Path:
        """
        Creates media in the format dictated by output_path suffix (.mp3, .opus, etc.).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ext = output_path.suffix.lower()

        # Step 1: Generate reference WAV in temporary location
        temp_wav = output_path.with_suffix(".temp_source.wav")
        try:
            if turns:
                SyntheticAudioGenerator.create_multi_speaker_wav(
                    temp_wav, turns=turns, total_duration=duration
                )
            else:
                SyntheticAudioGenerator.create_wav_pcm16(
                    temp_wav, duration=duration, frequency=440.0
                )

            if ext == ".wav":
                if output_path.exists():
                    output_path.unlink()
                shutil.move(str(temp_wav), str(output_path))
                return output_path

            if not has_ffmpeg():
                cls._pure_python_container_fallback(temp_wav, output_path, ext)
                return output_path

            # Step 2: Convert using FFmpeg
            ffmpeg_bin = _find_ffmpeg()
            if ext in [".mp4", ".mkv", ".webm"] or is_video:
                v_codec = "libvpx" if ext == ".webm" else "libx264"
                a_codec = "libopus" if ext == ".webm" else "aac"
                cmd = [
                    ffmpeg_bin, "-y", "-nostdin",
                    "-f", "lavfi", "-i", f"color=c=navy:s=320x240:r=10:d={duration}",
                    "-i", str(temp_wav),
                    "-c:v", v_codec, "-pix_fmt", "yuv420p",
                    "-c:a", a_codec,
                    "-shortest",
                    str(output_path)
                ]
            else:
                enc_args = cls.FORMAT_ENCODING_ARGS.get(ext, ["-c:a", "copy"])
                cmd = [ffmpeg_bin, "-y", "-nostdin", "-i", str(temp_wav)] + enc_args + [str(output_path)]

            subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                timeout=30,
            )
            return output_path
        finally:
            if temp_wav.exists():
                temp_wav.unlink(missing_ok=True)

    @classmethod
    def _pure_python_container_fallback(cls, src_wav: Path, target_path: Path, ext: str):
        """Creates minimal container byte signatures for testing when FFmpeg is not available."""
        if ext == ".mp3":
            target_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90d" + b"\x00" * 512)
        elif ext in [".ogg", ".opus"]:
            target_path.write_bytes(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 256)
        elif ext in [".mp4", ".m4a"]:
            target_path.write_bytes(b"\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00M4A mp42isom" + b"\x00" * 256)
        else:
            shutil.copy(str(src_wav), str(target_path))


# ============================================================================
# 3. Mock Whisper Model & Faster-Whisper Stubs
# ============================================================================

class MockWord:
    """Emulates faster_whisper.transcribe.Word."""
    def __init__(self, start: float, end: float, word: str, probability: float = 0.98):
        self.start = float(start)
        self.end = float(end)
        self.word = str(word)
        self.probability = float(probability)

    def __repr__(self):
        return f"MockWord({self.word}, {self.start:.2f}-{self.end:.2f})"


class MockSegment:
    """Emulates faster_whisper.transcribe.Segment."""
    def __init__(
        self,
        id: int,
        start: float,
        end: float,
        text: str,
        words: Optional[List[MockWord]] = None,
        avg_logprob: float = -0.15,
        no_speech_prob: float = 0.01,
    ):
        self.id = id
        self.seek = 0
        self.start = float(start)
        self.end = float(end)
        self.text = str(text)
        self.tokens = [1, 2, 3]
        self.temperature = 0.0
        self.avg_logprob = avg_logprob
        self.compression_ratio = 1.2
        self.no_speech_prob = no_speech_prob
        self.words = words or []


class MockTranscriptionInfo:
    """Emulates faster_whisper.transcribe.TranscriptionInfo."""
    def __init__(
        self,
        language: str = "pt",
        language_probability: float = 0.995,
        duration: float = 5.0,
    ):
        self.language = language
        self.language_probability = language_probability
        self.duration = float(duration)
        self.duration_after_vad = float(duration)
        self.all_language_probs = {language: language_probability, "en": 0.003, "es": 0.002}


class MockWhisperModel:
    """
    Deterministic stub for faster_whisper.WhisperModel.
    Provides instant offline transcriptions with accurate word timestamps.
    """
    VALID_MODELS = ["tiny", "base", "small", "medium", "large-v3"]

    def __init__(
        self,
        model_size_or_path: str = "base",
        device: str = "cpu",
        device_index: Union[int, List[int]] = 0,
        compute_type: str = "default",
        cpu_threads: int = 0,
        num_workers: int = 1,
        download_root: Optional[str] = None,
        local_files_only: bool = True,
    ):
        if model_size_or_path not in self.VALID_MODELS and not Path(str(model_size_or_path)).exists():
            raise ValueError(
                f"Invalid model_size '{model_size_or_path}'. Supported models: {self.VALID_MODELS}"
            )
        self.model_size = model_size_or_path
        self.device = device
        self.compute_type = compute_type
        self.custom_transcript: Optional[List[Tuple[float, float, str]]] = None
        self.is_silent_audio: bool = False

    def transcribe(
        self,
        audio: Union[str, Path, Any],
        language: Optional[str] = "pt",
        task: str = "transcribe",
        beam_size: int = 5,
        best_of: int = 5,
        temperature: Union[float, List[float], Tuple[float, ...]] = 0.0,
        word_timestamps: bool = True,
        **kwargs,
    ) -> Tuple[Iterable[MockSegment], MockTranscriptionInfo]:
        """Simulates speech transcription with word-level timestamps."""
        detected_lang = "pt" if language in [None, "auto", "pt"] else language

        duration = 5.0
        audio_path = Path(audio) if isinstance(audio, (str, Path)) else None
        if audio_path and audio_path.exists() and audio_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(audio_path), "rb") as wf:
                    duration = wf.getnframes() / float(wf.getframerate())
            except Exception:
                duration = 5.0

        if self.is_silent_audio or duration <= 0.05:
            info = MockTranscriptionInfo(language=detected_lang, duration=duration)
            return iter([]), info

        segments = []
        if self.custom_transcript:
            for idx, (s_start, s_end, s_text) in enumerate(self.custom_transcript):
                words = []
                tokens = s_text.split()
                if tokens:
                    w_dur = (s_end - s_start) / len(tokens)
                    for w_idx, t in enumerate(tokens):
                        w_start = s_start + (w_idx * w_dur)
                        w_end = w_start + w_dur
                        words.append(MockWord(w_start, w_end, t))
                segments.append(MockSegment(idx, s_start, s_end, s_text, words=words))
        else:
            text_phrases = [
                (0.2, 2.5, "Olá, bom dia, este é um teste de áudio."),
                (3.0, 4.8, "O sistema Estagiaúdio transcreve com precisão."),
            ]
            for idx, (s_start, s_end, s_text) in enumerate(text_phrases):
                if s_start >= duration:
                    break
                s_end = min(s_end, duration)
                words = []
                tokens = s_text.split()
                w_dur = (s_end - s_start) / max(1, len(tokens))
                for w_idx, t in enumerate(tokens):
                    words.append(MockWord(s_start + (w_idx * w_dur), s_start + ((w_idx + 1) * w_dur), t))
                segments.append(MockSegment(idx, s_start, s_end, s_text, words=words))

        info = MockTranscriptionInfo(language=detected_lang, duration=duration)
        return iter(segments), info


# ============================================================================
# 4. Standard Pytest Fixtures
# ============================================================================

@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Provides a fresh isolated temporary working directory."""
    return tmp_path


@pytest.fixture
def audio_generator() -> SyntheticAudioGenerator:
    """Fixture providing access to the pure Python audio signal generator."""
    return SyntheticAudioGenerator()


@pytest.fixture
def media_generator() -> MultiFormatMediaGenerator:
    """Fixture providing multi-format audio and video file generation."""
    return MultiFormatMediaGenerator()


@pytest.fixture
def sample_single_speaker_wav(tmp_path: Path) -> Path:
    """Generates a clean 5-second 16kHz mono WAV audio file with 440Hz tone."""
    out = tmp_path / "single_speaker_440hz.wav"
    return SyntheticAudioGenerator.create_wav_pcm16(
        output_path=out, duration=5.0, sample_rate=16000, frequency=440.0
    )


@pytest.fixture
def sample_two_speaker_wav(tmp_path: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """
    Generates a 10-second 2-speaker alternating dialogue.
    """
    out = tmp_path / "two_speaker_dialogue.wav"
    turns = [
        (0.0, 3.5, "Locutor 1"),
        (4.0, 7.5, "Locutor 2"),
        (7.5, 10.0, "Locutor 1"),
    ]
    return SyntheticAudioGenerator.create_multi_speaker_wav(out, turns=turns, total_duration=10.0)


@pytest.fixture
def sample_silent_wav(tmp_path: Path) -> Path:
    """Generates a 5-second pure digital silence 16kHz mono WAV file."""
    out = tmp_path / "pure_silence.wav"
    return SyntheticAudioGenerator.create_pure_silence_wav(out, duration=5.0)


@pytest.fixture
def sample_micro_wav(tmp_path: Path) -> Path:
    """Generates a micro-duration 80ms (0.08s) 16kHz mono WAV file."""
    out = tmp_path / "micro_80ms.wav"
    return SyntheticAudioGenerator.create_wav_pcm16(out, duration=0.08)


@pytest.fixture(params=["wav", "mp3", "opus", "ogg", "m4a", "aac", "mp4", "mkv", "webm"])
def parameterized_media_format(request, tmp_path: Path) -> Path:
    """Parametrized fixture yielding media files across all 9 supported extensions."""
    ext = getattr(request, "param", "wav")
    out = tmp_path / f"test_format_sample.{ext}"
    is_video = ext in ["mp4", "mkv", "webm"]
    return MultiFormatMediaGenerator.create_media_file(
        output_path=out, duration=3.0, is_video=is_video
    )


@pytest.fixture
def mock_whisper_engine(monkeypatch=None) -> MockWhisperModel:
    """
    Monkeypatches faster_whisper.WhisperModel with MockWhisperModel across all modules.
    """
    mock_instance = MockWhisperModel(model_size_or_path="base")
    if monkeypatch is not None:
        try:
            import estagiaudio.transcription.engine
            monkeypatch.setattr(estagiaudio.transcription.engine, "WhisperModel", lambda *a, **kw: mock_instance)
        except (ImportError, AttributeError):
            pass
    return mock_instance


@pytest.fixture
def sample_transcription_result() -> Any:
    """
    Returns a valid pre-populated TranscriptionResult DTO matching all project contracts.
    """
    try:
        from estagiaudio.models import (
            TranscriptionResult,
            TranscriptionMetadata,
            SpeakerStats,
            DialogueBlock,
            WordTimestamp,
        )
    except ImportError:
        from dataclasses import dataclass, field

        @dataclass
        class WordTimestamp:
            word: str
            original: str
            start: float
            end: float
            probability: float = 1.0

        @dataclass
        class DialogueBlock:
            speaker: str
            start: float
            end: float
            timestamp_display: str
            text: str
            words: List[WordTimestamp] = field(default_factory=list)

        @dataclass
        class SpeakerStats:
            speaker: str
            turn_count: int
            total_speech_time: float
            percentage_speech: float

        @dataclass
        class TranscriptionMetadata:
            filename: str
            duration_seconds: float
            formatted_duration: str
            language: str
            model_size: str
            speakers_detected: int
            transcribed_at: str

        @dataclass
        class TranscriptionResult:
            job_id: str
            metadata: TranscriptionMetadata
            speakers: List[SpeakerStats]
            dialogue: List[DialogueBlock]
            words: List[WordTimestamp]
            raw_text: str

    words_turn1 = [
        WordTimestamp(word="Olá,", original="Olá,", start=0.2, end=0.8, probability=0.99),
        WordTimestamp(word="bom", original="bom", start=0.9, end=1.2, probability=0.98),
        WordTimestamp(word="dia.", original="dia.", start=1.3, end=1.8, probability=0.97),
    ]
    words_turn2 = [
        WordTimestamp(word="Bom", original="Bom", start=2.2, end=2.5, probability=0.99),
        WordTimestamp(word="dia,", original="dia,", start=2.6, end=2.9, probability=0.98),
        WordTimestamp(word="Carlos.", original="Carlos.", start=3.0, end=3.6, probability=0.95),
    ]

    dialogue = [
        DialogueBlock(
            speaker="Locutor 1",
            start=0.2,
            end=1.8,
            timestamp_display="[00:00:00 - 00:00:01]",
            text="Olá, bom dia.",
            words=words_turn1,
        ),
        DialogueBlock(
            speaker="Locutor 2",
            start=2.2,
            end=3.6,
            timestamp_display="[00:00:02 - 00:00:03]",
            text="Bom dia, Carlos.",
            words=words_turn2,
        ),
    ]

    speakers = [
        SpeakerStats(speaker="Locutor 1", turn_count=1, total_speech_time=1.6, percentage_speech=53.33),
        SpeakerStats(speaker="Locutor 2", turn_count=1, total_speech_time=1.4, percentage_speech=46.67),
    ]

    metadata = TranscriptionMetadata(
        filename="entrevista_teste.mp3",
        duration_seconds=5.0,
        formatted_duration="00:00:05",
        language="pt",
        model_size="base",
        speakers_detected=2,
        transcribed_at="2026-08-15 14:30:00",
    )

    return TranscriptionResult(
        job_id="test-job-uuid-1234",
        metadata=metadata,
        speakers=speakers,
        dialogue=dialogue,
        words=words_turn1 + words_turn2,
        raw_text="Olá, bom dia. Bom dia, Carlos.",
    )


# ============================================================================
# 5. Milestone 1 Specific Fixtures
# ============================================================================

@pytest.fixture
def synthetic_wav(tmp_path: Path) -> Path:
    """Creates a 1-second 16kHz mono 16-bit PCM WAV (440Hz tone) using Python wave module."""
    wav_path = tmp_path / "synthetic_16k_mono.wav"
    sample_rate = 16000
    duration_sec = 1.0
    num_samples = int(sample_rate * duration_sec)

    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(0.5 * 32767.0 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        w.writeframes(frames)
    return wav_path


@pytest.fixture
def synthetic_stereo_wav(tmp_path: Path) -> Path:
    """Creates a 1-second 44.1kHz stereo 16-bit PCM WAV using Python wave module."""
    wav_path = tmp_path / "synthetic_44k_stereo.wav"
    sample_rate = 44100
    duration_sec = 1.0
    num_samples = int(sample_rate * duration_sec)

    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val_l = int(0.5 * 32767.0 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            val_r = int(0.5 * 32767.0 * math.sin(2.0 * math.pi * 880.0 * (i / sample_rate)))
            frames.extend(struct.pack("<hh", val_l, val_r))
        w.writeframes(frames)
    return wav_path


@pytest.fixture
def synthetic_mp3_audio(tmp_path: Path) -> Path:
    """Creates a 1.0s MP3 audio file via FFmpeg."""
    out_path = tmp_path / "synthetic_audio.mp3"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-c:a", "libmp3lame",
        str(out_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return out_path


@pytest.fixture
def synthetic_opus_audio(tmp_path: Path) -> Path:
    """Creates a 1.0s Opus audio file via FFmpeg."""
    out_path = tmp_path / "synthetic_audio.opus"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-c:a", "libopus",
        str(out_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return out_path


@pytest.fixture
def synthetic_ogg_audio(tmp_path: Path) -> Path:
    """Creates a 1.0s Vorbis in Ogg audio file via FFmpeg."""
    out_path = tmp_path / "synthetic_audio.ogg"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-c:a", "libvorbis",
        str(out_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return out_path


@pytest.fixture
def synthetic_m4a_audio(tmp_path: Path) -> Path:
    """Creates a 1.0s AAC in M4A audio file via FFmpeg."""
    out_path = tmp_path / "synthetic_audio.m4a"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-c:a", "aac",
        str(out_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return out_path


@pytest.fixture
def synthetic_aac_audio(tmp_path: Path) -> Path:
    """Creates a 1.0s ADTS AAC audio file via FFmpeg."""
    out_path = tmp_path / "synthetic_audio.aac"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-c:a", "aac",
        str(out_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return out_path


@pytest.fixture
def synthetic_mp4_video(tmp_path: Path) -> Path:
    """Creates a 1.5-second synthetic MP4 video with an AAC audio stream via FFmpeg."""
    mp4_path = tmp_path / "synthetic_video.mp4"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
        "-c:v", "libx264", "-c:a", "aac",
        "-shortest", str(mp4_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return mp4_path


@pytest.fixture
def synthetic_mkv_video(tmp_path: Path) -> Path:
    """Creates a 1.5-second synthetic MKV video with an AAC audio stream via FFmpeg."""
    mkv_path = tmp_path / "synthetic_video.mkv"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
        "-c:v", "libx264", "-c:a", "aac",
        "-shortest", str(mkv_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return mkv_path


@pytest.fixture
def synthetic_webm_video(tmp_path: Path) -> Path:
    """Creates a 1.5-second synthetic WebM video with an Opus audio stream via FFmpeg."""
    webm_path = tmp_path / "synthetic_video.webm"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
        "-c:v", "libvpx", "-c:a", "libopus",
        "-shortest", str(webm_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return webm_path


@pytest.fixture
def synthetic_silent_video(tmp_path: Path) -> Path:
    """Creates a synthetic MP4 video with NO audio track."""
    mp4_path = tmp_path / "synthetic_silent.mp4"
    ffmpeg_bin = _find_ffmpeg()
    cmd = [
        ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
        "-c:v", "libx264", "-an",
        str(mp4_path)
    ]
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    return mp4_path
