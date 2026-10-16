"""
estagiaudio.transcription.engine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Speech-to-Text inference engine using faster-whisper (CTranslate2).
Supports local CPU/CUDA inference, quantization (int8, float16, float32),
multilingual transcription, automatic language detection, and word timestamps.
"""

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

# Suppress Hugging Face Hub Windows symlink warnings for clean CLI/Web logs
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
warnings.filterwarnings("ignore", message=".*huggingface_hub.*symlinks.*")

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore

from estagiaudio.models import TranscriptionMetadata, WordTimestamp
from estagiaudio.transcription.timestamp import extract_all_word_timestamps

# In-memory cache of loaded WhisperModel instances keyed by runtime parameters
_MODEL_CACHE: Dict[Tuple[Any, ...], Any] = {}


SUPPORTED_MODELS = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
]


class WhisperEngineConfig:
    """
    Configuration parameters for the faster-whisper STT engine.
    """

    def __init__(
        self,
        model_size: str = "base",
        device: Literal["auto", "cuda", "cpu"] = "auto",
        compute_type: Literal["auto", "int8", "float16", "float32", "int8_float16", "int8_float32", "default"] = "auto",
        cpu_threads: int = 4,
        download_root: Optional[str] = None,
        local_files_only: bool = False,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.download_root = download_root or os.path.join(os.path.expanduser("~"), ".cache", "estagiaudio", "models")
        self.local_files_only = local_files_only

    def resolve_device_and_compute_type(self) -> Tuple[str, str]:
        """
        Resolves 'auto' device and compute_type to concrete runtime parameters.
        """
        resolved_device = self.device
        if resolved_device == "auto":
            try:
                import torch
                resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                resolved_device = "cpu"

        resolved_compute = self.compute_type
        if resolved_compute == "auto":
            if resolved_device == "cuda":
                resolved_compute = "float16"
            else:
                resolved_compute = "int8"

        return resolved_device, resolved_compute


class FasterWhisperTranscriber:
    """
    Speech-to-Text transcriber wrapping faster-whisper (CTranslate2).
    """

    def __init__(
        self,
        model_size: str = "base",
        device: Literal["auto", "cuda", "cpu"] = "auto",
        compute_type: Literal["auto", "int8", "float16", "float32", "int8_float16", "int8_float32", "default"] = "auto",
        cpu_threads: int = 4,
        download_root: Optional[str] = None,
        local_files_only: bool = False,
        model_instance: Optional[Any] = None,
    ):
        if (
            model_size not in SUPPORTED_MODELS
            and not Path(str(model_size)).exists()
            and not Path(str(model_size)).is_dir()
        ):
            raise ValueError(
                f"Unsupported model size '{model_size}'. Supported models: {SUPPORTED_MODELS}"
            )

        self.model_size = model_size
        self.config = WhisperEngineConfig(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            download_root=download_root,
            local_files_only=local_files_only,
        )
        self.resolved_device, self.resolved_compute_type = self.config.resolve_device_and_compute_type()
        self.cpu_threads = max(1, min(cpu_threads, os.cpu_count() or 1))
        self._model: Optional[Any] = model_instance

    @property
    def model(self) -> Any:
        """Returns the loaded WhisperModel instance (lazy initialized)."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self) -> Any:
        """Instantiates or retrieves from cache the underlying WhisperModel."""
        if WhisperModel is None:
            raise RuntimeError(
                "faster-whisper is not installed. Please install faster-whisper to use STT."
            )
        cache_key = (
            id(WhisperModel),
            self.model_size,
            self.resolved_device,
            self.resolved_compute_type,
            self.cpu_threads,
            self.config.download_root,
            self.config.local_files_only,
        )
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        instance = WhisperModel(
            model_size_or_path=self.model_size,
            device=self.resolved_device,
            compute_type=self.resolved_compute_type,
            cpu_threads=self.cpu_threads,
            download_root=self.config.download_root,
            local_files_only=self.config.local_files_only,
        )
        _MODEL_CACHE[cache_key] = instance
        return instance

    def transcribe(
        self,
        audio_path: Union[str, Path, Any],
        language: Optional[str] = "pt",
        task: str = "transcribe",
        beam_size: int = 5,
        best_of: int = 5,
        temperature: Union[float, List[float], Tuple[float, ...]] = 0.0,
        vad_filter: bool = True,
        vad_parameters: Optional[Dict[str, Any]] = None,
        word_timestamps: bool = True,
        initial_prompt: Optional[str] = (
            "Transcrição em português brasileiro com pontuação clara. "
            "Termos: art., §, inc., CPP, CP, CPC, STJ, STF, juiz, promotor, advogado, "
            "audiência de custódia, flagrante, habeas corpus, SisbaJud, BacenJud, Renajud, "
            "SEEU, BNMP, honorários, boletim de ocorrência, B.O., Conselho Tutelar, IPTU, "
            "rescisão, Florianópolis, Joinville, Balneário Camboriú, Itajaí."
        ),
        condition_on_previous_text: bool = False,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 4,
        apply_sanitizer: bool = True,
        apply_legal_normalization: bool = True,
        **kwargs,
    ) -> Tuple[List[WordTimestamp], str, TranscriptionMetadata]:
        """
        Transcribes an audio file into word-level timestamps, raw text, and metadata.
        Configured by default with anti-hallucination and repetition loop prevention.
        """
        # Validate path if string or Path
        if isinstance(audio_path, (str, Path)):
            p = Path(audio_path)
            if not p.exists() and not str(audio_path).startswith("dummy"):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            filename = p.name
        else:
            filename = "audio_stream.wav"

        # Resolve language
        target_lang = language
        if target_lang in ["auto", ""]:
            target_lang = None

        default_vad_params = {
            "threshold": 0.45,
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 250,
        }
        if vad_parameters:
            default_vad_params.update(vad_parameters)

        # Use multi-temperature fallback tuple when default 0.0 is passed so CTranslate2
        # automatically escapes high-compression / low-logprob decoder loops
        effective_temperature: Union[float, List[float], Tuple[float, ...]] = (
            (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
            if (isinstance(temperature, (int, float)) and float(temperature) == 0.0)
            else temperature
        )

        transcribe_kwargs: Dict[str, Any] = {
            "language": target_lang,
            "task": task,
            "beam_size": beam_size,
            "best_of": best_of,
            "temperature": effective_temperature,
            "vad_filter": vad_filter,
            "vad_parameters": default_vad_params if vad_filter else None,
            "word_timestamps": word_timestamps,
            "condition_on_previous_text": condition_on_previous_text,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "compression_ratio_threshold": 2.2,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = initial_prompt
        transcribe_kwargs.update(kwargs)

        segments_iter, info = self.model.transcribe(
            str(audio_path) if isinstance(audio_path, Path) else audio_path,
            **transcribe_kwargs
        )

        segments = list(segments_iter)

        detected_lang = getattr(info, "language", target_lang or "pt")
        duration = float(getattr(info, "duration", 0.0))

        if not segments:
            # Silence or empty audio
            from estagiaudio.alignment.minutagem import format_seconds_to_hhmmss
            meta = TranscriptionMetadata(
                filename=filename,
                duration_seconds=duration,
                formatted_duration=format_seconds_to_hhmmss(duration),
                language=detected_lang,
                model_size=self.model_size,
                speakers_detected=0,
            )
            return [], "", meta

        # Extract words
        words = extract_all_word_timestamps(segments)

        # Build raw text
        raw_text_parts = [seg.text.strip() for seg in segments if getattr(seg, "text", None)]
        raw_text = " ".join(raw_text_parts).strip()

        # Apply post-processing sanitizer if requested
        if apply_sanitizer:
            from estagiaudio.transcription.sanitizer import sanitize_words_and_text
            words, raw_text = sanitize_words_and_text(words, raw_text)

        # Apply legal normalization if requested
        if apply_legal_normalization:
            from estagiaudio.transcription.legal_normalizer import normalize_legal_text
            raw_text = normalize_legal_text(raw_text)

        from estagiaudio.alignment.minutagem import format_seconds_to_hhmmss
        meta = TranscriptionMetadata(
            filename=filename,
            duration_seconds=duration,
            formatted_duration=format_seconds_to_hhmmss(duration),
            language=detected_lang,
            model_size=self.model_size,
            speakers_detected=1,
            word_count=len(words),
        )

        return words, raw_text, meta


# Alias for compatibility
WhisperTranscriber = FasterWhisperTranscriber
