"""
estagiaudio.diarization.features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Multi-resolution 128-dimensional acoustic feature extraction.
Extracts 20-band MFCCs, Delta-MFCCs, Delta2-MFCCs, Spectral Centroid, Rolloff, Flux,
Zero-Crossing Rate, RMS Energy, and statistical pooling (mean, std, skewness).
Produces L2-normalized 128-dimensional dense speaker embedding vectors.
100% offline, zero network requests, pure local scientific Python.
"""

import math
from typing import List, Optional, Tuple, Union
import numpy as np


def hz_to_mel(hz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Converts frequency in Hz to Mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Converts Mel scale to frequency in Hz."""
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def create_mel_filterbank(
    num_filters: int = 20,
    n_fft: int = 512,
    sample_rate: int = 16000,
    low_freq: float = 20.0,
    high_freq: Optional[float] = None,
) -> np.ndarray:
    """
    Creates a triangular Mel filterbank matrix of shape (num_filters, n_fft // 2 + 1).

    Args:
        num_filters: Number of Mel filter bands (default: 20).
        n_fft: FFT window size (default: 512).
        sample_rate: Audio sample rate in Hz (default: 16000).
        low_freq: Lowest frequency in Hz (default: 20.0).
        high_freq: Highest frequency in Hz (default: sample_rate / 2 = 8000.0).

    Returns:
        Filterbank matrix of shape (num_filters, num_fft_bins).
    """
    if high_freq is None:
        high_freq = sample_rate / 2.0

    num_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, num_bins)

    low_mel = hz_to_mel(low_freq)
    high_mel = hz_to_mel(high_freq)
    mel_points = np.linspace(low_mel, high_mel, num_filters + 2)
    hz_points = mel_to_hz(mel_points)

    filterbank = np.zeros((num_filters, num_bins), dtype=np.float32)

    for i in range(num_filters):
        left_hz = hz_points[i]
        center_hz = hz_points[i + 1]
        right_hz = hz_points[i + 2]

        # Rising slope
        up_mask = (fft_freqs >= left_hz) & (fft_freqs <= center_hz)
        if center_hz > left_hz:
            filterbank[i, up_mask] = (fft_freqs[up_mask] - left_hz) / (center_hz - left_hz)

        # Falling slope
        down_mask = (fft_freqs >= center_hz) & (fft_freqs <= right_hz)
        if right_hz > center_hz:
            filterbank[i, down_mask] = (right_hz - fft_freqs[down_mask]) / (right_hz - center_hz)

        # Area normalization (optional standard practice)
        enorm = 2.0 / max(1e-6, (right_hz - left_hz))
        filterbank[i] *= enorm

    return filterbank


# Precomputed default filterbank for 16kHz audio
_DEFAULT_MEL_FB_20 = create_mel_filterbank(num_filters=20, n_fft=512, sample_rate=16000)


def compute_stft(
    samples: np.ndarray,
    frame_length: int = 400,  # 25ms at 16kHz
    hop_length: int = 160,    # 10ms at 16kHz
    n_fft: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Short-Time Fourier Transform (STFT) magnitude and power spectrograms.

    Args:
        samples: 1D float32 audio samples.
        frame_length: Frame window size in samples.
        hop_length: Hop increment in samples.
        n_fft: FFT point count.

    Returns:
        Tuple of (magnitude_spectrogram, power_spectrogram) shaped (num_frames, n_fft // 2 + 1).
    """
    if len(samples) < frame_length:
        samples = np.pad(samples, (0, frame_length - len(samples)))

    num_frames = max(1, 1 + (len(samples) - frame_length) // hop_length)
    shape = (num_frames, frame_length)
    strides = (samples.strides[0] * hop_length, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=shape, strides=strides)

    window = np.hamming(frame_length).astype(np.float32)
    windowed = frames * window

    # Compute RFFT
    fft_complex = np.fft.rfft(windowed, n=n_fft, axis=1)
    mag = np.abs(fft_complex).astype(np.float32)
    power = (mag ** 2).astype(np.float32)

    return mag, power


def dct_type2(x: np.ndarray, n_coeffs: int = 20) -> np.ndarray:
    """
    Computes Discrete Cosine Transform (DCT-II) along the last axis.

    Args:
        x: Input array of shape (..., num_features).
        n_coeffs: Number of DCT coefficients to retain.

    Returns:
        Array of shape (..., n_coeffs).
    """
    n = x.shape[-1]
    k = np.arange(n_coeffs).reshape(-1, 1)
    idx = np.arange(n)
    basis = np.cos(np.pi * k * (idx + 0.5) / n).astype(np.float32)
    
    dct_res = np.dot(x, basis.T)
    # Orthogonal scaling
    dct_res[:, 0] *= math.sqrt(1.0 / (4.0 * n))
    dct_res[:, 1:] *= math.sqrt(2.0 / (4.0 * n))
    return dct_res


def compute_deltas(features: np.ndarray, width: int = 5) -> np.ndarray:
    """
    Computes delta (first temporal derivative) of dynamic features.

    Args:
        features: Array of shape (num_frames, num_channels).
        width: Half-width for derivative calculation (default: 5).

    Returns:
        Delta features of shape (num_frames, num_channels).
    """
    num_frames, num_channels = features.shape
    if num_frames < 2:
        return np.zeros_like(features)

    order = width // 2
    if order < 1:
        order = 1

    padded = np.pad(features, ((order, order), (0, 0)), mode="edge")
    deltas = np.zeros_like(features)
    denom = 2.0 * sum(k ** 2 for k in range(1, order + 1))

    for k in range(1, order + 1):
        deltas += k * (padded[order + k : order + k + num_frames] - padded[order - k : order - k + num_frames])

    return deltas / max(1e-6, denom)


def compute_mfcc(
    samples: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 20,
    filterbank: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes MFCC, Delta-MFCC, and Delta2-MFCC features for audio samples.

    Args:
        samples: 1D float32 audio samples.
        sample_rate: Sample rate in Hz (default: 16000).
        n_mfcc: Number of MFCC coefficients (default: 20).
        filterbank: Optional precomputed Mel filterbank.

    Returns:
        Tuple of (mfcc, delta_mfcc, delta2_mfcc), each of shape (num_frames, 20).
    """
    if filterbank is None:
        filterbank = _DEFAULT_MEL_FB_20

    mag, power = compute_stft(samples, frame_length=400, hop_length=160, n_fft=512)
    
    # Filterbank energies
    mel_energy = np.dot(power, filterbank.T)
    log_mel = np.log(np.maximum(mel_energy, 1e-10))

    # DCT-II
    mfcc = dct_type2(log_mel, n_coeffs=n_mfcc)
    delta_mfcc = compute_deltas(mfcc, width=5)
    delta2_mfcc = compute_deltas(delta_mfcc, width=5)

    return mfcc, delta_mfcc, delta2_mfcc


def compute_spectral_features(
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Spectral Centroid, Rolloff, Flux, ZCR, and RMS Energy per frame.

    Args:
        samples: 1D float32 audio samples.
        sample_rate: Sample rate in Hz (default: 16000).

    Returns:
        Tuple of (centroid, rolloff, flux, zcr, rms), each 1D array of shape (num_frames,).
    """
    mag, _ = compute_stft(samples, frame_length=400, hop_length=160, n_fft=512)
    num_frames, num_bins = mag.shape

    freqs = np.linspace(0.0, sample_rate / 2.0, num_bins, dtype=np.float32)

    # 1. Spectral Centroid
    mag_sum = np.sum(mag, axis=1)
    centroid = np.sum(mag * freqs, axis=1) / np.maximum(mag_sum, 1e-10)

    # 2. Spectral Rolloff (85% energy threshold)
    cumsum = np.cumsum(mag, axis=1)
    threshold = 0.85 * np.maximum(mag_sum, 1e-10)[:, np.newaxis]
    rolloff_indices = np.argmax(cumsum >= threshold, axis=1)
    rolloff = freqs[rolloff_indices]

    # 3. Spectral Flux (difference from previous frame)
    flux = np.zeros(num_frames, dtype=np.float32)
    if num_frames > 1:
        diff = np.diff(mag, axis=0)
        flux[1:] = np.sqrt(np.sum(diff ** 2, axis=1))

    # 4. Zero Crossing Rate
    frame_length = 400
    hop_length = 160
    padded = samples if len(samples) >= frame_length else np.pad(samples, (0, frame_length - len(samples)))
    shape = (num_frames, frame_length)
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    signs = np.abs(np.diff(np.signbit(frames), axis=1))
    zcr = np.mean(signs, axis=1).astype(np.float32)

    # 5. RMS Energy
    rms = np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)

    return centroid, rolloff, flux, zcr, rms


def compute_skewness(data: np.ndarray, axis: int = 0) -> np.ndarray:
    """Computes sample skewness along the given axis with epsilon and clipping stabilization."""
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True)
    safe_std = np.maximum(std, 0.1)
    m3 = np.mean((data - mean) ** 3, axis=axis)
    skew = m3 / (safe_std.squeeze(axis=axis) ** 3)
    return np.clip(np.nan_to_num(skew, nan=0.0, posinf=0.0, neginf=0.0), -2.0, 2.0)


def compute_pitch_f0(
    samples: np.ndarray,
    sample_rate: int = 16000,
    speech_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """
    Estimates fundamental frequency (Pitch F0 in Hz), pitch variability (std),
    and harmonicity (voicing autocorrelation strength) across voiced frames.
    Covers both human vocal pitch (70Hz - 450Hz) and calibration tones (up to 1500Hz).
    """
    frame_length = 400
    hop_length = 160
    padded = samples if len(samples) >= frame_length else np.pad(samples, (0, frame_length - len(samples)))
    num_frames = max(1, 1 + (len(padded) - frame_length) // hop_length)
    shape = (num_frames, frame_length)
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    if speech_mask is not None and len(speech_mask) == num_frames and np.any(speech_mask):
        frames = frames[speech_mask]

    # Lag bounds strictly corresponding to human vocal fundamental frequency [75 Hz, 320 Hz]
    # so vowel first formants (F1 ~ 500-1100 Hz) never alias as F0 jumps
    min_lag = max(2, int(sample_rate / 320.0))
    max_lag = min(frame_length - 2, int(sample_rate / 75.0))
    if max_lag <= min_lag:
        return 0.0, 0.0, 0.0

    # Center frames and compute FFT-based autocorrelation for speed
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    energy = np.sum(centered ** 2, axis=1)
    valid_energy = energy > 1e-7
    if not np.any(valid_energy):
        return 0.0, 0.0, 0.0

    centered = centered[valid_energy]
    energy = energy[valid_energy]

    n_fft = 1024
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :frame_length]
    norm_acf = acf / np.maximum(energy[:, np.newaxis], 1e-9)

    search_region = norm_acf[:, min_lag:max_lag]
    peak_rel_idx = np.argmax(search_region, axis=1)
    peak_vals = np.max(search_region, axis=1)
    lags = min_lag + peak_rel_idx

    voiced = peak_vals > 0.30
    if not np.any(voiced):
        return 0.0, 0.0, float(np.mean(np.clip(peak_vals, 0.0, 1.0)))

    f0_vals = float(sample_rate) / lags[voiced].astype(np.float32)
    f0_mean = float(np.median(f0_vals))
    f0_std = float(np.std(f0_vals))
    voicing = float(np.mean(np.clip(peak_vals[voiced], 0.0, 1.0)))
    return f0_mean, f0_std, voicing


def extract_128d_features(
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> np.ndarray:
    """
    Extracts a standardized 128-dimensional acoustic embedding vector for an audio window.

    Composition (Total: 128-D):
    - MFCC (20 dims, with C0 energy attenuated so vocal timbre dominates over loudness):
        - Mean: 20 values
        - Std: 20 values
        - Skewness: 20 values
        -> 60 values
    - Delta-MFCC (20 dims):
        - Mean: 20 values
        - Std: 20 values
        -> 40 values
    - Delta2-MFCC (20 dims):
        - Mean: 20 values
        -> 20 values
    - Spectral, Pitch (F0) & Harmonicity features:
        - Centroid Mean: 1 value
        - Rolloff Mean: 1 value
        - Flux Mean: 1 value
        - ZCR Mean: 1 value
        - Pitch F0 Median (normalized): 1 value
        - Centroid Std: 1 value
        - Rolloff Std: 1 value
        - Voicing Harmonicity: 1 value
        -> 8 values

    Returns:
        L2-normalized 128-dimensional numpy float32 vector of shape (128,).
    """
    if len(samples) == 0:
        return np.zeros(128, dtype=np.float32)

    # Check for pure zero signal
    if np.max(np.abs(samples)) < 1e-5:
        vec = np.zeros(128, dtype=np.float32)
        vec[0] = 1.0  # Unit vector on silence
        return vec

    # Compute Spectral Features first to locate voice-active frames
    centroid, rolloff, flux, zcr, rms = compute_spectral_features(samples, sample_rate=sample_rate)
    max_rms = np.max(rms)
    if max_rms < 1e-5:
        vec = np.zeros(128, dtype=np.float32)
        vec[0] = 1.0
        return vec

    # Voice-activity mask within this window: ignore boundary silence frames
    speech_mask = rms > (0.10 * max_rms)
    if not np.any(speech_mask):
        speech_mask = np.ones(len(rms), dtype=bool)

    # Compute MFCCs and derivatives
    mfcc, delta_mfcc, delta2_mfcc = compute_mfcc(samples, sample_rate=sample_rate)

    # Filter speech frames
    mfcc_act = mfcc[speech_mask]
    d_mfcc_act = delta_mfcc[speech_mask]
    d2_mfcc_act = delta2_mfcc[speech_mask]

    # Normalize frequency metrics by Nyquist (sample_rate / 2.0) to bring to [0.0, 1.0]
    nyquist = sample_rate / 2.0
    norm_centroid = centroid[speech_mask] / nyquist
    norm_rolloff = rolloff[speech_mask] / nyquist
    norm_flux = np.log1p(flux[speech_mask])
    norm_zcr = zcr[speech_mask]

    # Compute fundamental frequency (F0) and voicing
    f0_mean, _, voicing = compute_pitch_f0(samples, sample_rate=sample_rate, speech_mask=speech_mask)
    norm_f0 = (f0_mean / 320.0) if f0_mean > 0.0 else 0.45

    # 1. MFCC stats (60) - Attenuate C0 (index 0, raw log energy) so microphone gain/volume
    # does not dominate cosine similarity over true cepstral vocal tract formants (C1..C19)
    mfcc_mean = np.mean(mfcc_act, axis=0).copy()
    mfcc_mean[0] *= 0.25
    mfcc_std = np.std(mfcc_act, axis=0).copy()
    mfcc_std[0] *= 0.25
    mfcc_skew = compute_skewness(mfcc_act, axis=0)

    # 2. Delta MFCC stats (40)
    d_mean = np.mean(d_mfcc_act, axis=0)
    d_std = np.clip(np.std(d_mfcc_act, axis=0), 0.0, 5.0)

    # 3. Delta2 MFCC stats (20)
    d2_mean = np.mean(d2_mfcc_act, axis=0)

    # 4. Normalized Spectral & Pitch F0 stats (8)
    spec_stats = np.array([
        np.mean(norm_centroid),
        np.mean(norm_rolloff),
        np.mean(norm_flux) * 0.25,
        np.mean(norm_zcr),
        norm_f0 * 0.6,
        np.std(norm_centroid),
        np.std(norm_rolloff),
        voicing * 0.3,
    ], dtype=np.float32)

    # Concatenate into 128-D vector with balanced scale
    feature_vector = np.concatenate([
        mfcc_mean,        # 20
        mfcc_std * 0.7,   # 20
        mfcc_skew * 0.4,  # 20
        d_mean,           # 20
        d_std * 0.6,      # 20
        d2_mean,          # 20
        spec_stats * 2.0, # 8
    ]).astype(np.float32)

    # Sanitize NaNs/Infs
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    # L2-normalization
    l2_norm = np.linalg.norm(feature_vector)
    if l2_norm > 1e-9:
        normalized = feature_vector / l2_norm
    else:
        normalized = np.zeros(128, dtype=np.float32)
        normalized[0] = 1.0

    return normalized


