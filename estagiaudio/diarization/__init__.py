"""
estagiaudio.diarization
~~~~~~~~~~~~~~~~~~~~~~~
100% Offline Speaker Diarization module for Estagiaúdio.
"""

from estagiaudio.diarization.cluster import (
    DiarizationSegment,
    OfflineDiarizer,
    agglomerative_clustering,
    apply_temporal_smoothing,
    compute_cosine_distance_matrix,
    compute_silhouette_score,
    estimate_optimal_speaker_count,
    sequential_speaker_naming,
)
from estagiaudio.diarization.features import (
    compute_mfcc,
    compute_spectral_features,
    extract_128d_features,
)
from estagiaudio.diarization.vad import (
    AudioWindow,
    compute_energy_and_zcr,
    detect_speech_segments,
    load_audio_16k_mono,
    slice_speech_into_windows,
)

__all__ = [
    "DiarizationSegment",
    "OfflineDiarizer",
    "AudioWindow",
    "load_audio_16k_mono",
    "compute_energy_and_zcr",
    "detect_speech_segments",
    "slice_speech_into_windows",
    "extract_128d_features",
    "compute_mfcc",
    "compute_spectral_features",
    "compute_cosine_distance_matrix",
    "agglomerative_clustering",
    "compute_silhouette_score",
    "estimate_optimal_speaker_count",
    "apply_temporal_smoothing",
    "sequential_speaker_naming",
]
