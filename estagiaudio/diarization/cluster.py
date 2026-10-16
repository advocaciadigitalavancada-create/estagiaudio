"""
estagiaudio.diarization.cluster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Acoustic clustering and speaker count estimation.
Computes Cosine distance matrices, runs Agglomerative Hierarchical Clustering (AHC),
evaluates Silhouette scores for automatic speaker count detection (K*),
enforces user-specified speaker count K, applies temporal smoothing,
and assigns sequential Portuguese speaker labels ('Locutor 1', 'Locutor 2', ...).
100% offline, zero network requests.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from estagiaudio.diarization.features import extract_128d_features
from estagiaudio.diarization.vad import (
    AudioWindow,
    detect_speech_segments,
    load_audio_16k_mono,
    slice_speech_into_windows,
)


@dataclass
class DiarizationSegment:
    """A diarized speech interval assigned to a speaker."""
    start: float
    end: float
    speaker: str
    cluster_id: int = 0


def compute_cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Computes pairwise Cosine distance matrix for L2-normalized embeddings.

    Args:
        embeddings: Array of shape (N, D).

    Returns:
        Square matrix of shape (N, N) with values in [0.0, 2.0].
    """
    if len(embeddings) == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Assumes embeddings are L2 normalized; cosine similarity = dot product
    sim = np.dot(embeddings, embeddings.T)
    # Cosine distance = 1.0 - similarity
    dist = 1.0 - sim
    dist = np.clip(dist, 0.0, 2.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)


def _run_raw_ahc(
    distance_matrix: np.ndarray,
    n_clusters: int,
    linkage: str = "average",
) -> np.ndarray:
    """Runs raw Agglomerative Hierarchical Clustering on a precomputed distance matrix."""
    n_samples = distance_matrix.shape[0]
    try:
        from sklearn.cluster import AgglomerativeClustering
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage=linkage,
        )
        return model.fit_predict(distance_matrix).astype(int)
    except Exception:
        try:
            from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
            from scipy.spatial.distance import squareform
            condensed = squareform(distance_matrix, checks=False)
            Z = scipy_linkage(condensed, method=linkage)
            labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
            return labels.astype(int)
        except Exception:
            return np.zeros(n_samples, dtype=int)


def agglomerative_clustering(
    distance_matrix: np.ndarray,
    n_clusters: int,
    linkage: str = "average",
) -> np.ndarray:
    """
    Performs Agglomerative Hierarchical Clustering (AHC) using a precomputed distance matrix.
    Includes automatic outlier micro-cluster protection for multi-window recordings so
    isolated coughs/breaths do not absorb a full speaker cluster slot.

    Args:
        distance_matrix: Precomputed pairwise distance matrix of shape (N, N).
        n_clusters: Target number of clusters.
        linkage: Linkage criterion ('average', 'complete', 'single').

    Returns:
        1D integer array of cluster labels of shape (N,).
    """
    n_samples = distance_matrix.shape[0]
    if n_samples == 0:
        return np.array([], dtype=int)
    if n_samples == 1 or n_clusters <= 1:
        return np.zeros(n_samples, dtype=int)

    n_clusters = max(1, min(n_clusters, n_samples))
    if n_clusters == n_samples:
        return np.arange(n_samples, dtype=int)

    labels = _run_raw_ahc(distance_matrix, n_clusters=n_clusters, linkage=linkage)

    # Outlier micro-cluster recovery for recordings with enough windows (N >= 16)
    # when target n_clusters is small (2..6) and raw AHC isolated 1-2 outlier noise frames
    min_viable_size = max(2, int(0.04 * n_samples))
    if n_samples >= 16 and 2 <= n_clusters <= 6:
        counts = np.bincount(labels, minlength=n_clusters)
        if np.min(counts) < min_viable_size and float(np.max(distance_matrix)) > 1e-4:
            # Identify core inlier windows (excluding top 8% extreme acoustic outliers)
            mean_dists = np.mean(distance_matrix, axis=1)
            cutoff = np.percentile(mean_dists, 92.0)
            inlier_mask = mean_dists <= cutoff
            if np.sum(inlier_mask) >= max(n_clusters * 2, int(0.8 * n_samples)):
                inlier_idx = np.where(inlier_mask)[0]
                sub_dist = distance_matrix[np.ix_(inlier_idx, inlier_idx)]
                inlier_labels = _run_raw_ahc(sub_dist, n_clusters=n_clusters, linkage="complete")

                # Compute medoids of inlier clusters and assign outliers to nearest medoid
                medoids = []
                for c in range(n_clusters):
                    members = inlier_idx[inlier_labels == c]
                    if len(members) > 0:
                        m_sub = distance_matrix[np.ix_(members, members)]
                        medoids.append(members[int(np.argmin(np.sum(m_sub, axis=1)))])
                    else:
                        medoids.append(inlier_idx[0])

                full_labels = np.zeros(n_samples, dtype=int)
                full_labels[inlier_idx] = inlier_labels
                outlier_idx = np.where(~inlier_mask)[0]
                for o_idx in outlier_idx:
                    dists_to_medoids = [float(distance_matrix[o_idx, m]) for m in medoids]
                    full_labels[o_idx] = int(np.argmin(dists_to_medoids))
                labels = full_labels

    return labels.astype(int)


def compute_silhouette_score(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Computes mean Silhouette score from a precomputed distance matrix.
    """
    n_samples = len(labels)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_samples <= 2 or n_clusters <= 1 or n_clusters >= n_samples:
        return 0.0

    try:
        from sklearn.metrics import silhouette_score
        return float(silhouette_score(distance_matrix, labels, metric="precomputed"))
    except Exception:
        pass

    # Pure NumPy implementation of silhouette score
    s_scores = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        own_cluster = labels[i]
        own_mask = (labels == own_cluster)
        own_count = np.sum(own_mask)

        if own_count > 1:
            a_i = np.sum(distance_matrix[i, own_mask]) / (own_count - 1)
        else:
            a_i = 0.0

        b_i = float("inf")
        for other_cluster in unique_labels:
            if other_cluster == own_cluster:
                continue
            other_mask = (labels == other_cluster)
            other_count = np.sum(other_mask)
            if other_count > 0:
                dist_to_other = np.mean(distance_matrix[i, other_mask])
                if dist_to_other < b_i:
                    b_i = dist_to_other

        max_ab = max(a_i, b_i)
        if max_ab > 1e-9:
            s_scores[i] = (b_i - a_i) / max_ab
        else:
            s_scores[i] = 0.0

    return float(np.mean(s_scores))


def compute_medoid_separation(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    k: int,
) -> float:
    """
    Computes the minimum pairwise distance between cluster medoids.
    Prevents false clustering of single-speaker recordings where Silhouette score
    artificially spikes on microscopic intra-speaker noise.
    """
    medoids = []
    for c in range(k):
        members = np.where(labels == c)[0]
        if len(members) == 0:
            continue
        sub_dist = distance_matrix[members][:, members]
        medoid_idx = members[np.argmin(np.sum(sub_dist, axis=1))]
        medoids.append(medoid_idx)

    if len(medoids) < 2:
        return 0.0

    min_dist = float("inf")
    for i in range(len(medoids)):
        for j in range(i + 1, len(medoids)):
            d = float(distance_matrix[medoids[i], medoids[j]])
            if d < min_dist:
                min_dist = d

    return min_dist if min_dist != float("inf") else 0.0


def estimate_optimal_speaker_count(
    distance_matrix: np.ndarray,
    max_k: int = 8,
    separation_threshold: float = 0.25,
    min_cluster_distance: float = 0.08,
) -> Tuple[int, np.ndarray]:
    """
    Estimates optimal speaker count K* via Silhouette score maximization
    constrained by minimum physical cluster separation and cluster balance.

    Args:
        distance_matrix: Pairwise distance matrix of shape (N, N).
        max_k: Maximum number of clusters to test.
        separation_threshold: Minimum silhouette score to accept K > 1.
        min_cluster_distance: Minimum medoid cosine distance to treat clusters as distinct speakers.

    Returns:
        Tuple of (optimal_k: int, best_labels: np.ndarray).
    """
    n_samples = distance_matrix.shape[0]
    if n_samples <= 2:
        return 1, np.zeros(n_samples, dtype=int)

    test_max_k = min(max_k, n_samples - 1)
    if test_max_k < 2:
        return 1, np.zeros(n_samples, dtype=int)

    best_k = 1
    best_score = -1.0
    best_labels = np.zeros(n_samples, dtype=int)
    min_cluster_share = max(2, int(0.08 * n_samples)) if n_samples >= 10 else 1

    for k in range(2, test_max_k + 1):
        labels = agglomerative_clustering(distance_matrix, n_clusters=k)
        counts = np.bincount(labels, minlength=k)
        # Reject candidate K if any cluster is a tiny noise artifact
        if np.min(counts) < min_cluster_share:
            continue

        score = compute_silhouette_score(distance_matrix, labels)
        medoid_sep = compute_medoid_separation(distance_matrix, labels, k)

        # Penalize unnecessary over-splitting so K=2 or K=3 is preferred over K=6+ on noisy speech
        effective_score = score - 0.02 * (k - 2)

        # Enforce both acoustic distance separation and silhouette quality
        if medoid_sep >= min_cluster_distance and effective_score > best_score and score >= separation_threshold:
            best_score = effective_score
            best_k = k
            best_labels = labels

    if best_score < 0.0 or best_k < 2:
        return 1, np.zeros(n_samples, dtype=int)

    return best_k, best_labels


def apply_temporal_smoothing(
    labels: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    Applies a 1D majority filter across sequential frame cluster labels.

    Args:
        labels: 1D array of cluster labels.
        kernel_size: Majority filter window width (odd integer, default: 3).

    Returns:
        Smoothed cluster labels array.
    """
    n = len(labels)
    if n < kernel_size:
        return labels.copy()

    smoothed = labels.copy()
    half = kernel_size // 2

    for i in range(half, n - half):
        window = labels[i - half : i + half + 1]
        counts = Counter(window)
        majority_label, _ = counts.most_common(1)[0]
        smoothed[i] = majority_label

    return smoothed


def sequential_speaker_naming(
    labels: np.ndarray,
) -> Tuple[List[str], Dict[int, str]]:
    """
    Maps cluster IDs to sequential Portuguese speaker names ('Locutor 1', 'Locutor 2', ...)
    in chronological order of first appearance.

    Args:
        labels: 1D array of cluster labels.

    Returns:
        Tuple of (speaker_name_list_per_segment, cluster_to_name_mapping_dict).
    """
    mapping: Dict[int, str] = {}
    speaker_names: List[str] = []
    counter = 1

    for lbl in labels:
        if lbl not in mapping:
            mapping[lbl] = f"Locutor {counter}"
            counter += 1
        speaker_names.append(mapping[lbl])

    return speaker_names, mapping


class OfflineDiarizer:
    """
    100% Offline Speaker Diarization Engine.
    Orchestrates VAD, 128-D acoustic feature extraction, Cosine AHC clustering,
    and minutagem segment generation.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        window_duration: float = 1.5,
        hop_duration: float = 0.75,
        max_speakers: int = 8,
    ):
        self.sample_rate = sample_rate
        self.window_duration = window_duration
        self.hop_duration = hop_duration
        self.max_speakers = max_speakers

    def diarize(
        self,
        audio: Union[str, Path, np.ndarray],
        num_speakers: Optional[int] = None,
    ) -> List[DiarizationSegment]:
        """
        Diarizes speech audio into speaker-attributed temporal segments.

        Args:
            audio: 16kHz mono WAV file path or numpy float32 array.
            num_speakers: User-specified speaker count K in [1..10], or None for auto detection.

        Returns:
            List of DiarizationSegment instances.
        """
        samples = load_audio_16k_mono(audio)
        if len(samples) == 0:
            return []

        # 1. Voice Activity Detection & Sliding Windows
        speech_segments = detect_speech_segments(samples, sample_rate=self.sample_rate)
        if not speech_segments:
            return []

        windows: List[AudioWindow] = slice_speech_into_windows(
            samples,
            sample_rate=self.sample_rate,
            window_duration=self.window_duration,
            hop_duration=self.hop_duration,
            speech_segments=speech_segments,
        )
        if not windows:
            return []

        # 2. Extract 128-D Acoustic Embeddings
        embeddings_list: List[np.ndarray] = []
        for win in windows:
            emb = extract_128d_features(win.samples, sample_rate=self.sample_rate)
            embeddings_list.append(emb)
        embeddings = np.array(embeddings_list, dtype=np.float32)

        # 3. Distance Matrix
        dist_matrix = compute_cosine_distance_matrix(embeddings)

        # 4. Clustering (Auto vs Fixed K)
        n_samples = len(windows)
        if num_speakers is not None and num_speakers >= 1:
            k = max(1, min(int(num_speakers), n_samples))
            raw_labels = agglomerative_clustering(dist_matrix, n_clusters=k)
        else:
            _, raw_labels = estimate_optimal_speaker_count(
                dist_matrix,
                max_k=self.max_speakers,
                separation_threshold=0.25,
                min_cluster_distance=0.08,
            )

        # 5. Temporal Smoothing
        smoothed_labels = apply_temporal_smoothing(raw_labels, kernel_size=3)

        # 6. Sequential Naming
        speaker_names, _ = sequential_speaker_naming(smoothed_labels)

        # 7. Build contiguous segments with clean disjunction at midpoint
        diarized_segments: List[DiarizationSegment] = []
        for i, (win, spk, lbl) in enumerate(zip(windows, speaker_names, smoothed_labels)):
            seg_start = win.start
            seg_end = win.end
            if i > 0 and smoothed_labels[i] != smoothed_labels[i - 1] and win.start < windows[i - 1].end:
                mid = round((win.start + windows[i - 1].end) / 2.0, 3)
                if diarized_segments:
                    diarized_segments[-1].end = mid
                seg_start = mid

            diarized_segments.append(
                DiarizationSegment(
                    start=seg_start,
                    end=seg_end,
                    speaker=spk,
                    cluster_id=int(lbl),
                )
            )

        # Merge adjacent same-speaker sub-windows
        merged_segments: List[DiarizationSegment] = []
        for seg in diarized_segments:
            if merged_segments and merged_segments[-1].speaker == seg.speaker and seg.start <= merged_segments[-1].end + 0.5:
                # Extend previous segment
                prev = merged_segments[-1]
                merged_segments[-1] = DiarizationSegment(
                    start=prev.start,
                    end=max(prev.end, seg.end),
                    speaker=prev.speaker,
                    cluster_id=prev.cluster_id,
                )
            else:
                merged_segments.append(seg)

        return merged_segments
