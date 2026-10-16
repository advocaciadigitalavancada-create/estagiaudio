"""
tests.unit.test_diarization
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit test suite for the 100% Offline Speaker Diarization pipeline.
Covers VAD, 128-D feature extraction, Cosine AHC clustering, auto K* detection,
and sequential speaker labeling.
"""

from pathlib import Path
import numpy as np
import pytest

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
from tests.conftest import SyntheticAudioGenerator


class TestVoiceActivityDetection:
    """Tests for offline VAD and audio windowing."""

    def test_load_audio_16k_mono_from_wav(self, sample_single_speaker_wav):
        samples = load_audio_16k_mono(sample_single_speaker_wav)
        assert isinstance(samples, np.ndarray)
        assert samples.dtype == np.float32
        assert len(samples) == 16000 * 5  # 5 seconds
        assert np.max(np.abs(samples)) <= 1.0

    def test_load_audio_nonexistent_file_raises_error(self):
        with pytest.raises(FileNotFoundError):
            load_audio_16k_mono("non_existent_audio_path_000.wav")

    def test_compute_energy_and_zcr(self, sample_single_speaker_wav):
        samples = load_audio_16k_mono(sample_single_speaker_wav)
        energy_db, zcr = compute_energy_and_zcr(samples)
        assert len(energy_db) > 0
        assert len(zcr) == len(energy_db)
        assert np.all(zcr >= 0.0)

    def test_vad_detects_speech_in_tone_audio(self, sample_single_speaker_wav):
        samples = load_audio_16k_mono(sample_single_speaker_wav)
        segments = detect_speech_segments(samples, sample_rate=16000)
        assert len(segments) >= 1
        assert segments[0][0] <= 0.5
        assert segments[0][1] >= 4.5

    def test_vad_returns_empty_on_pure_silence(self, sample_silent_wav):
        samples = load_audio_16k_mono(sample_silent_wav)
        segments = detect_speech_segments(samples, sample_rate=16000)
        assert segments == []

    def test_slice_speech_into_uniform_windows(self, sample_single_speaker_wav):
        samples = load_audio_16k_mono(sample_single_speaker_wav)
        windows = slice_speech_into_windows(
            samples, sample_rate=16000, window_duration=1.5, hop_duration=0.75
        )
        assert len(windows) >= 4
        for win in windows:
            assert isinstance(win, AudioWindow)
            assert win.end > win.start
            assert len(win.samples) == 24000  # 1.5s * 16000


class TestAcousticFeatureExtraction:
    """Tests for 128-D acoustic fingerprint extraction."""

    def test_extract_128d_features_dimension_and_norm(self, sample_single_speaker_wav):
        samples = load_audio_16k_mono(sample_single_speaker_wav)
        win_samples = samples[:24000]  # 1.5s
        emb = extract_128d_features(win_samples, sample_rate=16000)
        assert emb.shape == (128,)
        assert emb.dtype == np.float32
        norm = float(np.linalg.norm(emb))
        assert abs(norm - 1.0) < 1e-4

    def test_extract_128d_features_on_pure_silence(self):
        silence = np.zeros(24000, dtype=np.float32)
        emb = extract_128d_features(silence, sample_rate=16000)
        assert emb.shape == (128,)
        assert not np.isnan(emb).any()
        assert not np.isinf(emb).any()

    def test_mfcc_and_spectral_features_shapes(self):
        # 1.5s random sine wave
        t = np.linspace(0, 1.5, 24000, endpoint=False, dtype=np.float32)
        sine = 0.5 * np.sin(2 * np.pi * 440.0 * t)

        mfcc, d_mfcc, d2_mfcc = compute_mfcc(sine, sample_rate=16000, n_mfcc=20)
        assert mfcc.shape[-1] == 20
        assert d_mfcc.shape[-1] == 20
        assert d2_mfcc.shape[-1] == 20

        centroid, rolloff, flux, zcr, rms = compute_spectral_features(sine, sample_rate=16000)
        assert len(centroid) == len(mfcc)
        assert len(rolloff) == len(mfcc)
        assert len(flux) == len(mfcc)


class TestCosineClusteringAndSpeakerCount:
    """Tests for cosine distance, AHC clustering, and speaker estimation."""

    def test_cosine_distance_matrix_properties(self):
        # Create 3 orthogonal unit vectors
        emb = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ], dtype=np.float32)
        dist = compute_cosine_distance_matrix(emb)
        assert dist.shape == (3, 3)
        assert dist[0, 0] == 0.0
        assert dist[0, 2] == 0.0  # Identical vectors -> 0 distance
        assert abs(dist[0, 1] - 1.0) < 1e-4  # Orthogonal vectors -> 1.0 distance

    def test_agglomerative_clustering_fixed_k(self):
        dist = np.array([
            [0.0, 0.05, 0.9, 0.95],
            [0.05, 0.0, 0.92, 0.91],
            [0.9, 0.92, 0.0, 0.08],
            [0.95, 0.91, 0.08, 0.0],
        ], dtype=np.float32)

        labels = agglomerative_clustering(dist, n_clusters=2)
        assert len(labels) == 4
        # Segments 0,1 in one cluster, 2,3 in another
        assert labels[0] == labels[1]
        assert labels[2] == labels[3]
        assert labels[0] != labels[2]

    def test_estimate_optimal_speaker_count_two_speakers(self):
        # 2 clearly separated clusters of 4 points each
        cluster_a = np.repeat([[1.0] + [0.0]*127], 4, axis=0) + np.random.normal(0, 0.01, (4, 128)).astype(np.float32)
        cluster_b = np.repeat([[0.0, 1.0] + [0.0]*126], 4, axis=0) + np.random.normal(0, 0.01, (4, 128)).astype(np.float32)
        cluster_a /= np.linalg.norm(cluster_a, axis=1, keepdims=True)
        cluster_b /= np.linalg.norm(cluster_b, axis=1, keepdims=True)

        embeddings = np.vstack([cluster_a, cluster_b])
        dist = compute_cosine_distance_matrix(embeddings)

        k_opt, labels = estimate_optimal_speaker_count(dist, max_k=5)
        assert k_opt == 2
        assert labels[0] == labels[3]
        assert labels[4] == labels[7]
        assert labels[0] != labels[4]

    def test_estimate_optimal_speaker_count_monologue_fallback(self):
        # Single cluster
        embeddings = np.repeat([[1.0] + [0.0]*127], 6, axis=0) + np.random.normal(0, 0.001, (6, 128)).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        dist = compute_cosine_distance_matrix(embeddings)

        k_opt, labels = estimate_optimal_speaker_count(dist, max_k=4)
        assert k_opt == 1
        assert np.all(labels == 0)

    def test_apply_temporal_smoothing_removes_glitch(self):
        # Segment sequence with 1-frame glitch: [0, 0, 1, 0, 0]
        raw_labels = np.array([0, 0, 1, 0, 0], dtype=int)
        smoothed = apply_temporal_smoothing(raw_labels, kernel_size=3)
        assert list(smoothed) == [0, 0, 0, 0, 0]

    def test_sequential_speaker_naming_order(self):
        labels = np.array([3, 3, 7, 7, 3, 2], dtype=int)
        names, mapping = sequential_speaker_naming(labels)
        assert mapping[3] == "Locutor 1"
        assert mapping[7] == "Locutor 2"
        assert mapping[2] == "Locutor 3"
        assert names == ["Locutor 1", "Locutor 1", "Locutor 2", "Locutor 2", "Locutor 1", "Locutor 3"]


class TestOfflineDiarizerPipeline:
    """Full pipeline tests for OfflineDiarizer."""

    def test_diarize_two_speaker_dialogue(self, tmp_path: Path):
        turns = [
            (0.0, 3.0, "Locutor 1"),
            (3.5, 6.5, "Locutor 2"),
            (7.0, 10.0, "Locutor 1"),
        ]
        wav_path, _ = SyntheticAudioGenerator.create_multi_speaker_wav(
            tmp_path / "dialogue.wav", turns=turns, total_duration=10.0
        )

        diarizer = OfflineDiarizer(sample_rate=16000, window_duration=1.5, hop_duration=0.75)
        segments = diarizer.diarize(wav_path, num_speakers=2)

        assert len(segments) >= 2
        speakers = set(s.speaker for s in segments)
        assert len(speakers) == 2
        assert "Locutor 1" in speakers
        assert "Locutor 2" in speakers

    def test_diarize_single_speaker_monologue(self, sample_single_speaker_wav):
        diarizer = OfflineDiarizer()
        segments = diarizer.diarize(sample_single_speaker_wav)

        assert len(segments) >= 1
        speakers = set(s.speaker for s in segments)
        assert speakers == {"Locutor 1"}

    def test_diarize_silent_audio_returns_empty_list(self, sample_silent_wav):
        diarizer = OfflineDiarizer()
        segments = diarizer.diarize(sample_silent_wav)
        assert segments == []

    def test_diarize_user_fixed_k_mode(self, tmp_path: Path):
        turns = [
            (0.0, 2.0, "Locutor 1"),
            (2.5, 4.5, "Locutor 2"),
            (5.0, 7.0, "Locutor 3"),
        ]
        wav_path, _ = SyntheticAudioGenerator.create_multi_speaker_wav(
            tmp_path / "fixed_k.wav", turns=turns, total_duration=7.5
        )

        diarizer = OfflineDiarizer()
        segments = diarizer.diarize(wav_path, num_speakers=3)

        assert len(segments) >= 3
        speakers = set(s.speaker for s in segments)
        assert len(speakers) <= 3
