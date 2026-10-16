"""
estagiaudio.diarization.vad
~~~~~~~~~~~~~~~~~~~~~~~~~~~
100% Offline Voice Activity Detection (VAD) and temporal window slicing.
Operates on 16kHz mono audio using short-time energy and zero-crossing rate.
Zero external network calls or online token dependencies.
"""

import math
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, Tuple, Union
import wave
import numpy as np


class AudioWindow(NamedTuple):
    """A temporal audio window slice for acoustic feature extraction."""
    start: float
    end: float
    samples: np.ndarray


def load_audio_16k_mono(audio_input: Union[str, Path, np.ndarray]) -> np.ndarray:
    """
    Loads audio as a 1D float32 numpy array normalized to [-1.0, 1.0] at 16kHz.

    Args:
        audio_input: WAV file path or numpy array.

    Returns:
        1D float32 numpy array.
    """
    if isinstance(audio_input, np.ndarray):
        arr = audio_input.astype(np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if np.abs(arr).max() > 1.0:
            arr = arr / 32768.0
        return arr

    path = Path(audio_input)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth == 2:
        dtype = np.int16
        scale = 32768.0
    elif sampwidth == 1:
        dtype = np.uint8
        scale = 128.0
    elif sampwidth == 4:
        dtype = np.int32
        scale = 2147483648.0
    else:
        dtype = np.int16
        scale = 32768.0

    arr = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32)
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    if sampwidth == 1:
        arr = (arr - 128.0) / scale
    else:
        arr = arr / scale

    return arr


def compute_energy_and_zcr(
    samples: np.ndarray,
    frame_length: int = 512,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Short-Time Energy (in dB) and Zero-Crossing Rate per frame.

    Args:
        samples: 1D float32 audio samples.
        frame_length: Number of samples per frame (default: 512 / 32ms at 16kHz).
        hop_length: Number of samples between frames (default: 160 / 10ms at 16kHz).

    Returns:
        Tuple of (energy_db, zcr).
    """
    if len(samples) < frame_length:
        if len(samples) == 0:
            return np.array([]), np.array([])
        # Pad to frame_length
        padded = np.pad(samples, (0, frame_length - len(samples)))
    else:
        padded = samples

    num_frames = max(1, 1 + (len(padded) - frame_length) // hop_length)
    
    # Vectorized frame slicing
    shape = (num_frames, frame_length)
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    # Frame energy (sum of squares)
    energy = np.sum(frames ** 2, axis=1)
    energy_db = 10.0 * np.log10(np.maximum(energy, 1e-12))

    # Zero crossing rate
    sign_changes = np.abs(np.diff(np.signbit(frames), axis=1))
    zcr = np.mean(sign_changes, axis=1)

    return energy_db, zcr


def detect_speech_segments(
    samples: np.ndarray,
    sample_rate: int = 16000,
    frame_length: int = 512,
    hop_length: int = 160,
    energy_threshold_db: Optional[float] = None,
    min_speech_duration_s: float = 0.15,
    min_silence_duration_s: float = 0.3,
) -> List[Tuple[float, float]]:
    """
    Detects continuous speech intervals using energy thresholding and morphological smoothing.

    Args:
        samples: 1D float32 audio samples.
        sample_rate: Audio sample rate in Hz (default: 16000).
        frame_length: Samples per frame.
        hop_length: Samples per hop.
        energy_threshold_db: Threshold in dB. If None, computed adaptively.
        min_speech_duration_s: Minimum speech segment duration to keep.
        min_silence_duration_s: Minimum silence gap to trigger a split.

    Returns:
        List of (start_sec, end_sec) speech intervals.
    """
    if len(samples) == 0:
        return []

    # Check for pure silence
    max_amp = np.max(np.abs(samples))
    if max_amp < 1e-5:
        return []

    energy_db, zcr = compute_energy_and_zcr(samples, frame_length, hop_length)
    if len(energy_db) == 0:
        return []

    if energy_threshold_db is None:
        # Adaptive threshold: 15% between min and max energy, clamped between -55dB and -30dB
        e_min = float(np.percentile(energy_db, 10))
        e_max = float(np.percentile(energy_db, 95))
        if e_max - e_min < 6.0:
            # Low dynamic range: check if signal has meaningful sound
            if e_max < -50.0:
                return []
            threshold = e_min - 3.0
        else:
            threshold = e_min + 0.20 * (e_max - e_min)
            threshold = max(-55.0, min(-28.0, threshold))
    else:
        threshold = energy_threshold_db

    # Binary speech mask per frame
    speech_mask = energy_db > threshold

    # Morphological smoothing: close small silence gaps
    min_silence_frames = max(1, int(min_silence_duration_s * sample_rate / hop_length))
    min_speech_frames = max(1, int(min_speech_duration_s * sample_rate / hop_length))

    smoothed_mask = speech_mask.copy()
    
    # Fill small silence gaps
    silence_count = 0
    silence_start = -1
    for i, is_speech in enumerate(smoothed_mask):
        if not is_speech:
            if silence_start == -1:
                silence_start = i
            silence_count += 1
        else:
            if 0 < silence_count < min_silence_frames and silence_start > 0:
                smoothed_mask[silence_start:i] = True
            silence_start = -1
            silence_count = 0

    # Extract contiguous speech intervals
    segments: List[Tuple[float, float]] = []
    in_speech = False
    start_frame = 0

    for i, is_speech in enumerate(smoothed_mask):
        if is_speech and not in_speech:
            in_speech = True
            start_frame = i
        elif not is_speech and in_speech:
            in_speech = False
            duration_frames = i - start_frame
            if duration_frames >= min_speech_frames:
                start_sec = (start_frame * hop_length) / float(sample_rate)
                end_sec = (i * hop_length + frame_length) / float(sample_rate)
                total_duration = len(samples) / float(sample_rate)
                segments.append((round(start_sec, 3), round(min(total_duration, end_sec), 3)))

    if in_speech:
        duration_frames = len(smoothed_mask) - start_frame
        if duration_frames >= min_speech_frames:
            start_sec = (start_frame * hop_length) / float(sample_rate)
            total_duration = len(samples) / float(sample_rate)
            segments.append((round(start_sec, 3), round(total_duration, 3)))

    return segments


def slice_speech_into_windows(
    samples: np.ndarray,
    sample_rate: int = 16000,
    window_duration: float = 1.5,
    hop_duration: float = 0.75,
    speech_segments: Optional[List[Tuple[float, float]]] = None,
) -> List[AudioWindow]:
    """
    Slices speech regions into uniform sliding windows for acoustic embedding extraction.

    Args:
        samples: 1D float32 audio samples.
        sample_rate: Sample rate in Hz (16000).
        window_duration: Window size in seconds (default: 1.5s).
        hop_duration: Hop size in seconds (default: 0.75s).
        speech_segments: Optional precomputed speech segments. If None, detected via VAD.

    Returns:
        List of AudioWindow namedtuples (start, end, samples).
    """
    if len(samples) == 0:
        return []

    if speech_segments is None:
        speech_segments = detect_speech_segments(samples, sample_rate=sample_rate)

    if not speech_segments:
        return []

    win_samples = int(window_duration * sample_rate)
    hop_samples = int(hop_duration * sample_rate)
    total_audio_len = len(samples)

    windows: List[AudioWindow] = []

    for seg_start, seg_end in speech_segments:
        start_idx = int(seg_start * sample_rate)
        end_idx = min(total_audio_len, int(seg_end * sample_rate))
        seg_len = end_idx - start_idx

        if seg_len <= 0:
            continue

        if seg_len <= win_samples:
            # Segment shorter than window: pad or use full slice
            slice_data = samples[start_idx:end_idx]
            if len(slice_data) < win_samples:
                slice_data = np.pad(slice_data, (0, win_samples - len(slice_data)))
            windows.append(AudioWindow(start=seg_start, end=seg_end, samples=slice_data))
        else:
            # Sliding windows across segment
            curr = start_idx
            last_start = -1
            while curr + win_samples <= end_idx:
                w_start = curr / float(sample_rate)
                w_end = (curr + win_samples) / float(sample_rate)
                slice_data = samples[curr : curr + win_samples]
                windows.append(AudioWindow(start=round(w_start, 3), end=round(w_end, 3), samples=slice_data))
                last_start = curr
                curr += hop_samples

            # Trailing sub-window if not covered and not almost completely overlapping with last window
            if curr < end_idx and (end_idx - curr) >= (hop_samples // 2):
                tail_start = max(start_idx, end_idx - win_samples)
                if last_start < 0 or (tail_start - last_start) >= (hop_samples // 2):
                    w_start = tail_start / float(sample_rate)
                    w_end = end_idx / float(sample_rate)
                    slice_data = samples[tail_start:end_idx]
                    if len(slice_data) < win_samples:
                        slice_data = np.pad(slice_data, (0, win_samples - len(slice_data)))
                    windows.append(AudioWindow(start=round(w_start, 3), end=round(w_end, 3), samples=slice_data))

    return windows
