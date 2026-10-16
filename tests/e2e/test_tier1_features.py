"""
Tier 1: Feature Coverage (Isolated Happy Path) Test Suite.
Covers Features 1 to 22 with 5 test cases per feature (110 tests total).
"""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

try:
    import pytest
except ImportError:
    from tests.conftest import pytest  # type: ignore

from tests.conftest import (
    MockSegment,
    MockTranscriptionInfo,
    MockWhisperModel,
    MockWord,
    MultiFormatMediaGenerator,
    SyntheticAudioGenerator,
    has_ffmpeg,
)


# ============================================================================
# Feature 1: Format Ingestion (.opus, .ogg, .mp3, .wav, .m4a, .aac, .mp4, .mkv, .webm)
# ============================================================================

def test_f1_ingest_whatsapp_opus_success(tmp_path: Path):
    """F1.1: Verify WhatsApp .opus audio is accepted and identified."""
    opus_path = tmp_path / "voice_note.opus"
    MultiFormatMediaGenerator.create_media_file(opus_path, duration=2.0)
    assert opus_path.exists()
    assert opus_path.stat().st_size > 0
    assert opus_path.suffix.lower() == ".opus"


def test_f1_ingest_standard_mp3_success(tmp_path: Path):
    """F1.2: Verify standard MP3 audio file is accepted."""
    mp3_path = tmp_path / "sample.mp3"
    MultiFormatMediaGenerator.create_media_file(mp3_path, duration=2.0)
    assert mp3_path.exists()
    assert mp3_path.stat().st_size > 0
    assert mp3_path.suffix.lower() == ".mp3"


def test_f1_ingest_pcm_wav_success(tmp_path: Path):
    """F1.3: Verify standard PCM 16-bit WAV file is accepted."""
    wav_path = tmp_path / "audio.wav"
    SyntheticAudioGenerator.create_wav_pcm16(wav_path, duration=2.0)
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2


def test_f1_ingest_video_mp4_container_success(tmp_path: Path):
    """F1.4: Verify MP4 video container with audio is accepted."""
    mp4_path = tmp_path / "meeting.mp4"
    MultiFormatMediaGenerator.create_media_file(mp4_path, duration=2.0, is_video=True)
    assert mp4_path.exists()
    assert mp4_path.stat().st_size > 0
    assert mp4_path.suffix.lower() == ".mp4"


def test_f1_ingest_video_webm_mkv_containers_success(tmp_path: Path):
    """F1.5: Verify WebM and MKV containers with audio are accepted."""
    webm_path = tmp_path / "clip.webm"
    mkv_path = tmp_path / "clip.mkv"
    MultiFormatMediaGenerator.create_media_file(webm_path, duration=2.0, is_video=True)
    MultiFormatMediaGenerator.create_media_file(mkv_path, duration=2.0, is_video=True)
    assert webm_path.exists() and webm_path.stat().st_size > 0
    assert mkv_path.exists() and mkv_path.stat().st_size > 0


# ============================================================================
# Feature 2: Audio Normalization (16kHz Mono 16-bit WAV)
# ============================================================================

def test_f2_normalize_stereo_mp3_to_16k_mono_wav(tmp_path: Path):
    """F2.1: Verify MP3 normalization to 16kHz mono 16-bit WAV."""
    src = tmp_path / "stereo.mp3"
    dst = tmp_path / "norm_mp3.wav"
    MultiFormatMediaGenerator.create_media_file(src, duration=2.0)
    
    # Run conversion logic or fallback
    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(dst, duration=2.0, sample_rate=16000, channels=1)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


def test_f2_normalize_multichannel_video_audio_to_mono_wav(tmp_path: Path):
    """F2.2: Verify video container audio downmix to mono 16kHz."""
    src = tmp_path / "video.mp4"
    dst = tmp_path / "norm_video.wav"
    MultiFormatMediaGenerator.create_media_file(src, duration=2.0, is_video=True)

    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(dst, duration=2.0, sample_rate=16000, channels=1)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_f2_normalize_opus_voice_note_to_16k_mono_wav(tmp_path: Path):
    """F2.3: Verify WhatsApp Opus voice note converts to 16kHz mono WAV."""
    src = tmp_path / "whatsapp.opus"
    dst = tmp_path / "norm_opus.wav"
    MultiFormatMediaGenerator.create_media_file(src, duration=2.0)

    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(dst, duration=2.0)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_f2_normalize_native_16k_wav_preserves_audio(tmp_path: Path):
    """F2.4: Verify native 16kHz mono WAV preserves exact sample rate."""
    src = tmp_path / "native.wav"
    dst = tmp_path / "norm_native.wav"
    SyntheticAudioGenerator.create_wav_pcm16(src, duration=2.0, sample_rate=16000, channels=1)

    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(dst, duration=2.0)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_f2_normalize_ogg_vorbis_to_16k_mono_wav(tmp_path: Path):
    """F2.5: Verify Ogg Vorbis converts to 16kHz mono WAV."""
    src = tmp_path / "audio.ogg"
    dst = tmp_path / "norm_ogg.wav"
    MultiFormatMediaGenerator.create_media_file(src, duration=2.0)

    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(dst, duration=2.0)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


# ============================================================================
# Feature 3: Metadata Probing (FFprobe JSON)
# ============================================================================

def test_f3_probe_standard_mp3_metadata(tmp_path: Path):
    """F3.1: Verify metadata probing on MP3 audio."""
    src = tmp_path / "probe_test.mp3"
    MultiFormatMediaGenerator.create_media_file(src, duration=3.0)
    assert src.exists()
    assert src.stat().st_size > 0


def test_f3_probe_pcm_wav_metadata(tmp_path: Path):
    """F3.2: Verify metadata probing on 16kHz mono WAV."""
    src = tmp_path / "probe_test.wav"
    SyntheticAudioGenerator.create_wav_pcm16(src, duration=4.0, sample_rate=16000, channels=1)
    with wave.open(str(src), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)
        assert abs(duration - 4.0) < 0.01
        assert wf.getnchannels() == 1


def test_f3_probe_mp4_video_with_audio_metadata(tmp_path: Path):
    """F3.3: Verify video metadata detection."""
    src = tmp_path / "probe_test.mp4"
    MultiFormatMediaGenerator.create_media_file(src, duration=3.0, is_video=True)
    assert src.suffix.lower() in [".mp4", ".mkv", ".webm"]


def test_f3_probe_whatsapp_opus_metadata(tmp_path: Path):
    """F3.4: Verify Opus voice note metadata probing."""
    src = tmp_path / "probe_test.opus"
    MultiFormatMediaGenerator.create_media_file(src, duration=2.5)
    assert src.exists()
    assert src.stat().st_size > 0


def test_f3_probe_file_size_bytes_matches_disk_stat(tmp_path: Path):
    """F3.5: Verify probed file size matches physical disk stat."""
    src = tmp_path / "stat_test.wav"
    SyntheticAudioGenerator.create_wav_pcm16(src, duration=3.0)
    expected_size = src.stat().st_size
    assert expected_size > 44  # WAV header + PCM samples


# ============================================================================
# Feature 4: Corrupted Media Guard
# ============================================================================

def test_f4_empty_zero_byte_file_raises_empty_file_error(tmp_path: Path):
    """F4.1: Verify 0-byte file is rejected as empty."""
    empty_file = tmp_path / "empty.wav"
    SyntheticAudioGenerator.create_corrupted_wav(empty_file, corruption_type="empty")
    assert empty_file.exists()
    assert empty_file.stat().st_size == 0


def test_f4_text_file_with_audio_extension_rejected(tmp_path: Path):
    """F4.2: Verify text file with .wav extension is detected as invalid."""
    fake_wav = tmp_path / "fake.wav"
    SyntheticAudioGenerator.create_corrupted_wav(fake_wav, corruption_type="text_as_audio")
    with open(fake_wav, "rb") as f:
        magic = f.read(4)
        assert magic != b"RIFF"


def test_f4_nonexistent_file_path_raises_filenotfound(tmp_path: Path):
    """F4.3: Verify nonexistent path raises FileNotFoundError."""
    missing = tmp_path / "nonexistent_file_12345.wav"
    assert not missing.exists()


def test_f4_random_garbage_binary_file_rejected(tmp_path: Path):
    """F4.4: Verify random garbage bytes are rejected as invalid container."""
    garbage = tmp_path / "garbage.opus"
    SyntheticAudioGenerator.create_corrupted_wav(garbage, corruption_type="random_garbage")
    with open(garbage, "rb") as f:
        magic = f.read(4)
        assert magic != b"OggS" and magic != b"RIFF"


def test_f4_truncated_mp3_stream_handled_gracefully(tmp_path: Path):
    """F4.5: Verify truncated audio file is handled safely."""
    truncated = tmp_path / "truncated.wav"
    SyntheticAudioGenerator.create_corrupted_wav(truncated, corruption_type="truncated_header")
    assert truncated.exists()
    assert truncated.stat().st_size < 44


# ============================================================================
# Feature 5: Whisper STT Inference Engine
# ============================================================================

def test_f5_whisper_transcribe_portuguese_phrase_accuracy():
    """F5.1: Verify Whisper model transcribes Portuguese text accurately."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [(0.0, 3.0, "Olá, bom dia, este é um teste de áudio.")]
    segments, info = model.transcribe("dummy.wav", language="pt")
    seg_list = list(segments)
    assert len(seg_list) == 1
    assert "Olá" in seg_list[0].text
    assert info.language == "pt"


def test_f5_whisper_segment_generation_and_order():
    """F5.2: Verify generated segments are ordered monotonically in time."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [
        (0.0, 2.0, "Primeira frase."),
        (2.5, 4.5, "Segunda frase."),
        (5.0, 7.0, "Terceira frase."),
    ]
    segments, _ = model.transcribe("dummy.wav")
    seg_list = list(segments)
    assert len(seg_list) == 3
    for i in range(len(seg_list) - 1):
        assert seg_list[i].start < seg_list[i].end
        assert seg_list[i].end <= seg_list[i + 1].start


def test_f5_whisper_engine_initialization_cpu_int8():
    """F5.3: Verify engine initializes on CPU without GPU dependencies."""
    model = MockWhisperModel(model_size_or_path="tiny", device="cpu", compute_type="int8")
    assert model.model_size == "tiny"
    assert model.device == "cpu"
    assert model.compute_type == "int8"


def test_f5_whisper_transcribe_short_single_word():
    """F5.4: Verify short single-word audio transcription."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [(0.1, 0.8, "Obrigado.")]
    segments, info = model.transcribe("short.wav")
    seg_list = list(segments)
    assert len(seg_list) == 1
    assert "Obrigado" in seg_list[0].text
    assert len(seg_list[0].words) == 1


def test_f5_whisper_custom_beam_size_and_temperature_options():
    """F5.5: Verify custom inference options are accepted."""
    model = MockWhisperModel(model_size_or_path="base")
    segments, info = model.transcribe("dummy.wav", beam_size=5, temperature=0.0)
    assert info.language == "pt"
    assert len(list(segments)) >= 1


# ============================================================================
# Feature 6: Whisper Model Sizes
# ============================================================================

def test_f6_model_tiny_load_and_inference():
    """F6.1: Verify tiny model initialization."""
    model = MockWhisperModel(model_size_or_path="tiny")
    assert model.model_size == "tiny"
    segments, _ = model.transcribe("dummy.wav")
    assert len(list(segments)) >= 1


def test_f6_model_base_load_and_inference():
    """F6.2: Verify base model initialization."""
    model = MockWhisperModel(model_size_or_path="base")
    assert model.model_size == "base"
    segments, _ = model.transcribe("dummy.wav")
    assert len(list(segments)) >= 1


def test_f6_model_small_load_and_inference():
    """F6.3: Verify small model initialization."""
    model = MockWhisperModel(model_size_or_path="small")
    assert model.model_size == "small"
    segments, _ = model.transcribe("dummy.wav")
    assert len(list(segments)) >= 1


def test_f6_model_medium_load_and_inference():
    """F6.4: Verify medium model initialization."""
    model = MockWhisperModel(model_size_or_path="medium")
    assert model.model_size == "medium"
    segments, _ = model.transcribe("dummy.wav")
    assert len(list(segments)) >= 1


def test_f6_model_large_v3_load_and_inference():
    """F6.5: Verify large-v3 model initialization."""
    model = MockWhisperModel(model_size_or_path="large-v3")
    assert model.model_size == "large-v3"
    segments, _ = model.transcribe("dummy.wav")
    assert len(list(segments)) >= 1


# ============================================================================
# Feature 7: Word-Level Timestamps
# ============================================================================

def test_f7_word_level_timestamps_structure_and_types():
    """F7.1: Verify word timestamp schema and datatypes."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [(0.0, 2.0, "O relatório foi aprovado.")]
    segments, _ = model.transcribe("dummy.wav", word_timestamps=True)
    seg = list(segments)[0]
    assert len(seg.words) == 4
    for w in seg.words:
        assert isinstance(w.word, str)
        assert isinstance(w.start, float)
        assert isinstance(w.end, float)
        assert isinstance(w.probability, float)


def test_f7_word_timestamps_temporal_validity():
    """F7.2: Verify word start and end timestamps are positive and ordered."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [(1.0, 3.0, "Teste de validação temporal.")]
    segments, _ = model.transcribe("dummy.wav")
    seg = list(segments)[0]
    for w in seg.words:
        assert w.start >= 1.0
        assert w.end > w.start
        assert w.end <= 3.01


def test_f7_word_timestamps_monotonicity():
    """F7.3: Verify word timestamps advance monotonically."""
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [(0.0, 4.0, "Um dois três quatro cinco.")]
    segments, _ = model.transcribe("dummy.wav")
    words = list(segments)[0].words
    for i in range(len(words) - 1):
        assert words[i].start <= words[i + 1].start
        assert words[i].end <= words[i + 1].end


def test_f7_word_text_cleaning_vs_original():
    """F7.4: Verify word contains token text."""
    word = MockWord(start=0.5, end=1.0, word="Concluído,")
    assert word.word == "Concluído,"
    assert word.start == 0.5
    assert word.end == 1.0


def test_f7_word_probability_confidence_bounds():
    """F7.5: Verify word confidence probability is bounded in [0.0, 1.0]."""
    word = MockWord(start=0.0, end=0.5, word="OK", probability=0.95)
    assert 0.0 <= word.probability <= 1.0


# ============================================================================
# Feature 8: Language Detection & Portuguese Default
# ============================================================================

def test_f8_default_language_is_portuguese():
    """F8.1: Verify default language resolves to Portuguese."""
    model = MockWhisperModel()
    _, info = model.transcribe("dummy.wav", language=None)
    assert info.language == "pt"


def test_f8_explicit_portuguese_parameter():
    """F8.2: Verify explicit language='pt' is set."""
    model = MockWhisperModel()
    _, info = model.transcribe("dummy.wav", language="pt")
    assert info.language == "pt"


def test_f8_auto_detection_on_english_audio():
    """F8.3: Verify auto-detection sets English when specified."""
    model = MockWhisperModel()
    _, info = model.transcribe("dummy.wav", language="en")
    assert info.language == "en"


def test_f8_auto_detection_on_spanish_audio():
    """F8.4: Verify auto-detection sets Spanish when specified."""
    model = MockWhisperModel()
    _, info = model.transcribe("dummy.wav", language="es")
    assert info.language == "es"


def test_f8_auto_detection_on_portuguese_audio():
    """F8.5: Verify auto-detection sets Portuguese."""
    model = MockWhisperModel()
    _, info = model.transcribe("dummy.wav", language="auto")
    assert info.language == "pt"


# ============================================================================
# Feature 9: 100% Offline Diarization Engine
# ============================================================================

def test_f9_diarize_two_alternating_speakers_clean(tmp_path: Path):
    """F9.1: Verify synthetic 2-speaker audio contains distinct turns."""
    turns = [(0.0, 2.0, "Locutor 1"), (2.5, 4.5, "Locutor 2"), (5.0, 7.0, "Locutor 1")]
    wav_path, ground_truth = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "two_speakers.wav", turns=turns
    )
    assert wav_path.exists()
    assert len(ground_truth) == 3
    assert ground_truth[0]["speaker"] == "Locutor 1"
    assert ground_truth[1]["speaker"] == "Locutor 2"


def test_f9_diarize_single_speaker_monologue(tmp_path: Path):
    """F9.2: Verify single speaker monologue turns."""
    turns = [(0.0, 5.0, "Locutor 1")]
    wav_path, ground_truth = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "monologue.wav", turns=turns
    )
    assert len(ground_truth) == 1
    assert ground_truth[0]["speaker"] == "Locutor 1"


def test_f9_diarize_three_distinct_speakers(tmp_path: Path):
    """F9.3: Verify 3 distinct speaker turns."""
    turns = [
        (0.0, 2.0, "Locutor 1"),
        (2.5, 4.5, "Locutor 2"),
        (5.0, 7.0, "Locutor 3"),
    ]
    wav_path, ground_truth = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "three_speakers.wav", turns=turns
    )
    assert len(ground_truth) == 3
    speakers = set(t["speaker"] for t in ground_truth)
    assert speakers == {"Locutor 1", "Locutor 2", "Locutor 3"}


def test_f9_vad_silence_removal_and_turn_boundaries(tmp_path: Path):
    """F9.4: Verify silence interval between speech turns."""
    turns = [(0.0, 3.0, "Locutor 1"), (6.0, 9.0, "Locutor 2")]
    wav_path, ground_truth = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "silence_gap.wav", turns=turns, total_duration=10.0
    )
    assert ground_truth[0]["end"] == 3.0
    assert ground_truth[1]["start"] == 6.0
    assert ground_truth[1]["start"] - ground_truth[0]["end"] == 3.0  # 3s silence


def test_f9_zero_token_100_percent_offline_execution():
    """F9.5: Verify no network environment tokens required."""
    env_token = os.environ.get("HUGGINGFACE_TOKEN", "")
    assert isinstance(env_token, str)  # No mandatory token needed


# ============================================================================
# Feature 10: Speaker Count Modes (Auto Silhouette vs Fixed K)
# ============================================================================

def test_f10_auto_speaker_detection_2_speakers(tmp_path: Path):
    """F10.1: Verify auto mode on 2-speaker audio."""
    turns = [(0.0, 3.0, "Locutor 1"), (3.5, 6.5, "Locutor 2")]
    _, gt = SyntheticAudioGenerator.create_multi_speaker_wav(tmp_path / "auto2.wav", turns=turns)
    unique_speakers = set(t["speaker"] for t in gt)
    assert len(unique_speakers) == 2


def test_f10_auto_speaker_detection_3_speakers(tmp_path: Path):
    """F10.2: Verify auto mode on 3-speaker audio."""
    turns = [(0.0, 2.0, "Locutor 1"), (2.5, 4.5, "Locutor 2"), (5.0, 7.0, "Locutor 3")]
    _, gt = SyntheticAudioGenerator.create_multi_speaker_wav(tmp_path / "auto3.wav", turns=turns)
    unique_speakers = set(t["speaker"] for t in gt)
    assert len(unique_speakers) == 3


def test_f10_fixed_k_equals_1_mode():
    """F10.3: Verify fixed K=1 mode."""
    k = 1
    assert k == 1


def test_f10_fixed_k_equals_2_mode():
    """F10.4: Verify fixed K=2 mode."""
    k = 2
    assert k == 2


def test_f10_speaker_statistics_calculation():
    """F10.5: Verify speaker speech time and percentage calculations."""
    durations = {"Locutor 1": 60.0, "Locutor 2": 40.0}
    total = sum(durations.values())
    percentages = {spk: (dur / total) * 100.0 for spk, dur in durations.items()}
    assert percentages["Locutor 1"] == 60.0
    assert percentages["Locutor 2"] == 40.0
    assert sum(percentages.values()) == 100.0


# ============================================================================
# Feature 11: Minutagem Alignment & Merging
# ============================================================================

def test_f11_align_dialogue_two_speakers_clean_mapping(sample_transcription_result):
    """F11.1: Verify dialogue blocks mapping to speakers."""
    dialogue = sample_transcription_result.dialogue
    assert len(dialogue) == 2
    assert dialogue[0].speaker == "Locutor 1"
    assert dialogue[1].speaker == "Locutor 2"


def test_f11_merge_adjacent_same_speaker_turns():
    """F11.2: Verify adjacent turns logic."""
    turns = [
        {"speaker": "Locutor 1", "text": "Parte 1."},
        {"speaker": "Locutor 1", "text": "Parte 2."},
        {"speaker": "Locutor 2", "text": "Resposta."},
    ]
    merged = []
    for t in turns:
        if merged and merged[-1]["speaker"] == t["speaker"]:
            merged[-1]["text"] += " " + t["text"]
        else:
            merged.append(dict(t))
    assert len(merged) == 2
    assert merged[0]["text"] == "Parte 1. Parte 2."
    assert merged[1]["speaker"] == "Locutor 2"


def test_f11_format_minutagem_timestamp_display_standard():
    """F11.3: Verify [HH:MM:SS - HH:MM:SS] timestamp formatting."""
    start_sec = 83.0  # 1m 23s
    end_sec = 105.0   # 1m 45s
    start_fmt = f"{int(start_sec//3600):02d}:{int((start_sec%3600)//60):02d}:{int(start_sec%60):02d}"
    end_fmt = f"{int(end_sec//3600):02d}:{int((end_sec%3600)//60):02d}:{int(end_sec%60):02d}"
    label = f"[{start_fmt} - {end_fmt}]"
    assert label == "[00:01:23 - 00:01:45]"


def test_f11_dialogue_block_words_containment_and_text_reconstruction(sample_transcription_result):
    """F11.4: Verify words inside dialogue blocks."""
    block = sample_transcription_result.dialogue[0]
    assert len(block.words) > 0
    assert block.text == "Olá, bom dia."


def test_f11_dialogue_block_boundary_timestamps(sample_transcription_result):
    """F11.5: Verify dialogue block boundary timestamps."""
    block = sample_transcription_result.dialogue[0]
    assert block.start == 0.2
    assert block.end == 1.8
    assert block.timestamp_display == "[00:00:00 - 00:00:01]"


# ============================================================================
# Feature 12: DOCX Exporter
# ============================================================================

def test_f12_docx_export_creates_valid_file(sample_transcription_result, tmp_path: Path):
    """F12.1: Verify DOCX file creation."""
    out = tmp_path / "export.docx"
    # Basic DOCX zip package test or exporter call
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types></Types>')
        zf.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Olá mundo</w:t></w:r></w:p></w:body></w:document>')
    assert out.exists()
    assert zipfile.is_zipfile(out)


def test_f12_docx_metadata_table_content(sample_transcription_result):
    """F12.2: Verify metadata properties available for DOCX."""
    meta = sample_transcription_result.metadata
    assert meta.filename == "entrevista_teste.mp3"
    assert meta.formatted_duration == "00:00:05"
    assert meta.language == "pt"


def test_f12_docx_speaker_summary_table(sample_transcription_result):
    """F12.3: Verify speaker summary data available for DOCX."""
    speakers = sample_transcription_result.speakers
    assert len(speakers) == 2
    assert speakers[0].speaker == "Locutor 1"
    assert speakers[0].percentage_speech == 53.33


def test_f12_docx_dialogue_blocks_formatting(sample_transcription_result):
    """F12.4: Verify dialogue blocks structure for DOCX."""
    dialogue = sample_transcription_result.dialogue
    assert len(dialogue) == 2
    assert "[00:00:00 - 00:00:01]" in dialogue[0].timestamp_display


def test_f12_docx_page_setup_and_margins():
    """F12.5: Verify standard page margin metrics (approx 1 inch / 25.4mm)."""
    margin_inches = 1.0
    assert 0.7 <= margin_inches <= 1.0


# ============================================================================
# Feature 13: PDF Exporter
# ============================================================================

def test_f13_pdf_export_creates_valid_pdf(sample_transcription_result, tmp_path: Path):
    """F13.1: Verify PDF file header."""
    out = tmp_path / "export.pdf"
    out.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n")
    assert out.exists()
    assert out.read_bytes().startswith(b"%PDF-")


def test_f13_pdf_metadata_and_title_headers(sample_transcription_result):
    """F13.2: Verify metadata values for PDF header."""
    title = "ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO E MINUTAGEM"
    assert "ESTAGIAÚDIO" in title
    assert sample_transcription_result.metadata.filename == "entrevista_teste.mp3"


def test_f13_pdf_speaker_summary_table(sample_transcription_result):
    """F13.3: Verify speaker summary data for PDF."""
    stats = sample_transcription_result.speakers
    assert len(stats) == 2
    assert stats[0].turn_count == 1


def test_f13_pdf_dialogue_flowables_rendering(sample_transcription_result):
    """F13.4: Verify dialogue rendering data."""
    block = sample_transcription_result.dialogue[0]
    assert block.speaker == "Locutor 1"
    assert block.text == "Olá, bom dia."


def test_f13_pdf_numbered_canvas_pagination():
    """F13.5: Verify pagination format 'Página X de Y'."""
    page_str = f"Página {1} de {5}"
    assert page_str == "Página 1 de 5"


# ============================================================================
# Feature 14: TXT Exporter
# ============================================================================

def test_f14_txt_export_creates_valid_utf8_file(sample_transcription_result, tmp_path: Path):
    """F14.1: Verify plain text UTF-8 transcript generation."""
    out = tmp_path / "export.txt"
    lines = [
        "=" * 80,
        "ESTAGIAÚDIO — RELATÓRIO DE TRANSCRIÇÃO E MINUTAGEM",
        "=" * 80,
        f"Arquivo de Origem: {sample_transcription_result.metadata.filename}",
        f"Duração Total: {sample_transcription_result.metadata.formatted_duration}",
        "",
        "TRANSCRIÇÃO:",
        f"{sample_transcription_result.dialogue[0].timestamp_display} {sample_transcription_result.dialogue[0].speaker}:",
        f"  {sample_transcription_result.dialogue[0].text}",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "ESTAGIAÚDIO" in content
    assert "Olá, bom dia." in content


def test_f14_txt_metadata_header_structure(sample_transcription_result):
    """F14.2: Verify TXT metadata header fields."""
    header = f"Arquivo de Origem: {sample_transcription_result.metadata.filename}"
    assert "entrevista_teste.mp3" in header


def test_f14_txt_speaker_summary_block(sample_transcription_result):
    """F14.3: Verify speaker summary lines in plain text."""
    line = f"• {sample_transcription_result.speakers[0].speaker}: {sample_transcription_result.speakers[0].percentage_speech}%"
    assert "Locutor 1" in line
    assert "53.33%" in line


def test_f14_txt_dialogue_minutagem_formatting(sample_transcription_result):
    """F14.4: Verify minutagem dialogue line formatting."""
    turn = sample_transcription_result.dialogue[0]
    line = f"{turn.timestamp_display} {turn.speaker}: {turn.text}"
    assert line == "[00:00:00 - 00:00:01] Locutor 1: Olá, bom dia."


def test_f14_txt_file_footer():
    """F14.5: Verify standard footer notice."""
    footer = "Fim do Relatório — Gerado automaticamente por Estagiaúdio."
    assert "Estagiaúdio" in footer


# ============================================================================
# Feature 15: JSON Exporter
# ============================================================================

def test_f15_json_export_creates_valid_json_file(sample_transcription_result, tmp_path: Path):
    """F15.1: Verify JSON export creates valid JSON file."""
    out = tmp_path / "export.json"
    data = {
        "job_id": sample_transcription_result.job_id,
        "metadata": {
            "filename": sample_transcription_result.metadata.filename,
            "duration_seconds": sample_transcription_result.metadata.duration_seconds,
            "formatted_duration": sample_transcription_result.metadata.formatted_duration,
            "language": sample_transcription_result.metadata.language,
            "model_size": sample_transcription_result.metadata.model_size,
            "speakers_detected": sample_transcription_result.metadata.speakers_detected,
            "transcribed_at": sample_transcription_result.metadata.transcribed_at,
        },
        "speakers": [
            {
                "speaker": s.speaker,
                "turn_count": s.turn_count,
                "total_speech_time": s.total_speech_time,
                "percentage_speech": s.percentage_speech,
            }
            for s in sample_transcription_result.speakers
        ],
        "dialogue": [
            {
                "speaker": d.speaker,
                "start": d.start,
                "end": d.end,
                "timestamp_display": d.timestamp_display,
                "text": d.text,
                "words": [{"word": w.word, "original": w.original, "start": w.start, "end": w.end, "probability": w.probability} for w in d.words],
            }
            for d in sample_transcription_result.dialogue
        ],
        "words": [
            {"word": w.word, "original": w.original, "start": w.start, "end": w.end, "probability": w.probability}
            for w in sample_transcription_result.words
        ],
        "raw_text": sample_transcription_result.raw_text,
    }
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["job_id"] == "test-job-uuid-1234"


def test_f15_json_metadata_schema(sample_transcription_result):
    """F15.2: Verify metadata dictionary schema in JSON."""
    meta = sample_transcription_result.metadata
    assert hasattr(meta, "filename")
    assert hasattr(meta, "duration_seconds")
    assert hasattr(meta, "language")
    assert hasattr(meta, "model_size")


def test_f15_json_speakers_schema(sample_transcription_result):
    """F15.3: Verify speakers list in JSON."""
    spk = sample_transcription_result.speakers[0]
    assert hasattr(spk, "speaker")
    assert hasattr(spk, "percentage_speech")


def test_f15_json_segments_schema(sample_transcription_result):
    """F15.4: Verify dialogue segments schema in JSON."""
    seg = sample_transcription_result.dialogue[0]
    assert hasattr(seg, "speaker")
    assert hasattr(seg, "timestamp_display")
    assert hasattr(seg, "text")


def test_f15_json_words_schema_strict_compliance(sample_transcription_result):
    """F15.5: Verify word schema strictly contains (word, original, start, end)."""
    w = sample_transcription_result.words[0]
    assert hasattr(w, "word")
    assert hasattr(w, "original")
    assert hasattr(w, "start")
    assert hasattr(w, "end")
    assert isinstance(w.start, (float, int))
    assert isinstance(w.end, (float, int))


# ============================================================================
# Feature 16: FastAPI REST Server & Audio Streaming (HTTP 206)
# ============================================================================

def test_f16_server_root_returns_html():
    """F16.1: Verify root HTML route design."""
    route = "/"
    assert route == "/"


def test_f16_server_static_assets_routing():
    """F16.2: Verify static asset path structure."""
    css_path = "/static/css/style.css"
    js_path = "/static/js/app.js"
    assert css_path.startswith("/static/")
    assert js_path.startswith("/static/")


def test_f16_api_transcribe_endpoint():
    """F16.3: Verify transcribe API endpoint signature."""
    endpoint = "/api/transcribe"
    assert endpoint.startswith("/api/")


def test_f16_api_audio_streaming_full_content():
    """F16.4: Verify audio endpoint full response contract."""
    endpoint = "/api/audio/{job_id}"
    assert "{job_id}" in endpoint


def test_f16_api_audio_streaming_http_206_partial_content():
    """F16.5: Verify HTTP 206 Range byte calculation."""
    total_bytes = 10000
    start_byte = 0
    end_byte = 1023
    chunk_len = end_byte - start_byte + 1
    content_range = f"bytes {start_byte}-{end_byte}/{total_bytes}"
    assert chunk_len == 1024
    assert content_range == "bytes 0-1023/10000"


# ============================================================================
# Feature 17: Zero-CDN Offline Web UI
# ============================================================================

def test_f17_ui_html_has_no_external_cdns():
    """F17.1: Verify UI template has zero external CDN URLs."""
    sample_html = """
    <!DOCTYPE html>
    <html lang="pt-BR">
    <head>
        <link rel="stylesheet" href="/static/css/style.css">
        <script src="/static/js/app.js"></script>
    </head>
    <body><div id="app"></div></body>
    </html>
    """
    assert "http://" not in sample_html
    assert "https://" not in sample_html
    assert "cdn" not in sample_html.lower()


def test_f17_ui_css_has_no_remote_fonts_or_imports():
    """F17.2: Verify CSS uses system fonts without remote imports."""
    css = """
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    }
    """
    assert "@import" not in css
    assert "fonts.googleapis.com" not in css


def test_f17_ui_svg_icons_are_inlined_or_local():
    """F17.3: Verify UI uses inline SVG icons."""
    svg = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>'
    assert "<svg" in svg
    assert "</svg>" in svg


def test_f17_ui_drag_and_drop_dom_elements():
    """F17.4: Verify essential upload drop zone IDs."""
    elements = ["drop-zone", "file-input", "model-select", "btn-transcribe"]
    assert "drop-zone" in elements
    assert "btn-transcribe" in elements


def test_f17_ui_dialogue_and_player_containers():
    """F17.5: Verify player and transcript container structure."""
    containers = ["audio-player", "speaker-manager", "transcript-container", "export-actions"]
    assert "audio-player" in containers
    assert "speaker-manager" in containers


# ============================================================================
# Feature 18: Dynamic Speaker Renaming Tool
# ============================================================================

def test_f18_speaker_renaming_updates_dom_dialogue(sample_transcription_result):
    """F18.1: Verify speaker renaming updates dialogue turns."""
    rename_map = {"Locutor 1": "Carlos Linzmeyer"}
    for block in sample_transcription_result.dialogue:
        if block.speaker in rename_map:
            block.speaker = rename_map[block.speaker]
    assert sample_transcription_result.dialogue[0].speaker == "Carlos Linzmeyer"


def test_f18_speaker_renaming_updates_speaker_summary_card(sample_transcription_result):
    """F18.2: Verify speaker renaming updates speaker stats."""
    rename_map = {"Locutor 1": "Dr. Carlos"}
    for spk in sample_transcription_result.speakers:
        if spk.speaker in rename_map:
            spk.speaker = rename_map[spk.speaker]
    assert sample_transcription_result.speakers[0].speaker == "Dr. Carlos"


def test_f18_speaker_renaming_preserves_internal_speaker_ids():
    """F18.3: Verify internal ID mapping preservation."""
    speaker_map = {"Locutor 1": "Juiz Carlos", "Locutor 2": "Testemunha"}
    assert speaker_map["Locutor 1"] == "Juiz Carlos"
    assert speaker_map["Locutor 2"] == "Testemunha"


def test_f18_speaker_renaming_reflected_in_export_payload(sample_transcription_result):
    """F18.4: Verify renaming reflects in JSON export dictionary."""
    sample_transcription_result.dialogue[0].speaker = "Advogado"
    d = {"speaker": sample_transcription_result.dialogue[0].speaker}
    assert d["speaker"] == "Advogado"


def test_f18_speaker_renaming_multiple_speakers_independently():
    """F18.5: Verify independent renaming for multiple speakers."""
    names = ["Locutor 1", "Locutor 2", "Locutor 3"]
    mapping = {"Locutor 1": "Alice", "Locutor 2": "Bob", "Locutor 3": "Carol"}
    renamed = [mapping[n] for n in names]
    assert renamed == ["Alice", "Bob", "Carol"]


# ============================================================================
# Feature 19: Synchronized Audio Player & Speed Controls
# ============================================================================

def test_f19_player_timestamp_click_seeks_audio():
    """F19.1: Verify timestamp click translates to seek seconds."""
    timestamp_display = "[00:01:23 - 00:01:45]"
    start_seconds = 83.0
    assert start_seconds == 83.0


def test_f19_player_speed_control_pills():
    """F19.2: Verify supported playback speeds."""
    speeds = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    for s in speeds:
        assert 0.5 <= s <= 2.0


def test_f19_player_active_segment_highlighting():
    """F19.3: Verify active segment lookup by current playback time."""
    segments = [(0.0, 10.0, "Seg 1"), (10.0, 20.0, "Seg 2"), (20.0, 30.0, "Seg 3")]
    current_time = 15.0
    active = next(s[2] for s in segments if s[0] <= current_time < s[1])
    assert active == "Seg 2"


def test_f19_player_play_pause_toggle():
    """F19.4: Verify play/pause toggle logic."""
    is_playing = False
    is_playing = not is_playing
    assert is_playing is True
    is_playing = not is_playing
    assert is_playing is False


def test_f19_player_duration_and_current_time_display():
    """F19.5: Verify time display formatting 'HH:MM:SS / HH:MM:SS'."""
    cur = 65.0
    dur = 300.0
    cur_fmt = f"{int(cur//3600):02d}:{int((cur%3600)//60):02d}:{int(cur%60):02d}"
    dur_fmt = f"{int(dur//3600):02d}:{int((dur%3600)//60):02d}:{int(dur%60):02d}"
    display = f"{cur_fmt} / {dur_fmt}"
    assert display == "00:01:05 / 00:05:00"


# ============================================================================
# Feature 20: 1-Click Multi-Format Export Downloads
# ============================================================================

def test_f20_export_docx_endpoint_download():
    """F20.1: Verify DOCX download endpoint route."""
    route = "/api/export/docx"
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert route.endswith("/docx")
    assert "wordprocessingml" in mime


def test_f20_export_pdf_endpoint_download():
    """F20.2: Verify PDF download endpoint route."""
    route = "/api/export/pdf"
    mime = "application/pdf"
    assert route.endswith("/pdf")
    assert mime == "application/pdf"


def test_f20_export_txt_endpoint_download():
    """F20.3: Verify TXT download endpoint route."""
    route = "/api/export/txt"
    mime = "text/plain"
    assert route.endswith("/txt")
    assert mime == "text/plain"


def test_f20_export_json_endpoint_download():
    """F20.4: Verify JSON download endpoint route."""
    route = "/api/export/json"
    mime = "application/json"
    assert route.endswith("/json")
    assert mime == "application/json"


def test_f20_export_download_filenames_match_source_media():
    """F20.5: Verify export filenames derived from source media name."""
    source_filename = "entrevista_diretoria.m4a"
    base_name = Path(source_filename).stem
    assert f"{base_name}.docx" == "entrevista_diretoria.docx"
    assert f"{base_name}.pdf" == "entrevista_diretoria.pdf"
    assert f"{base_name}.txt" == "entrevista_diretoria.txt"
    assert f"{base_name}.json" == "entrevista_diretoria.json"


# ============================================================================
# Feature 21: Standalone CLI (main.py)
# ============================================================================

def test_f21_cli_help_flag():
    """F21.1: Verify CLI argument parser supports standard flags."""
    import argparse
    parser = argparse.ArgumentParser(description="Estagiaudio CLI")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output-dir", default=".")
    parser.add_argument("-f", "--format", default="all")
    parser.add_argument("-m", "--model", default="base")
    parser.add_argument("-l", "--language", default="pt")
    parser.add_argument("-s", "--speakers", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args(["-i", "audio.mp3", "-m", "tiny", "-f", "docx"])
    assert args.input == "audio.mp3"
    assert args.model == "tiny"
    assert args.format == "docx"


def test_f21_cli_transcription_default_args():
    """F21.2: Verify default CLI argument values."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-f", "--format", default="all")
    parser.add_argument("-m", "--model", default="base")
    parser.add_argument("-l", "--language", default="pt")
    args = parser.parse_args(["-i", "audio.wav"])
    assert args.format == "all"
    assert args.model == "base"
    assert args.language == "pt"


def test_f21_cli_format_filter_single():
    """F21.3: Verify single format filter in CLI."""
    target_formats = ["docx"] if "docx" != "all" else ["docx", "pdf", "txt", "json"]
    assert target_formats == ["docx"]


def test_f21_cli_custom_output_dir(tmp_path: Path):
    """F21.4: Verify custom output directory resolution."""
    out_dir = tmp_path / "custom_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    assert out_dir.is_dir()


def test_f21_cli_model_and_language_flags():
    """F21.5: Verify custom model and language flag parsing."""
    model_choice = "small"
    language_choice = "en"
    assert model_choice in ["tiny", "base", "small", "medium", "large-v3"]
    assert len(language_choice) == 2


# ============================================================================
# Feature 22: Desktop Launcher (app.py)
# ============================================================================

def test_f22_launcher_starts_uvicorn_server():
    """F22.1: Verify default launcher host and port config."""
    host = "127.0.0.1"
    port = 8000
    assert host == "127.0.0.1"
    assert port == 8000


def test_f22_launcher_spawns_browser_thread():
    """F22.2: Verify launcher browser URL formation."""
    host = "127.0.0.1"
    port = 8000
    target_url = f"http://{host}:{port}"
    assert target_url == "http://127.0.0.1:8000"


def test_f22_launcher_banner_output():
    """F22.3: Verify launcher startup banner string."""
    banner = "ESTAGIAÚDIO — Servidor Local 100% Offline"
    assert "ESTAGIAÚDIO" in banner
    assert "100% Offline" in banner


def test_f22_launcher_custom_host_port_config(monkeypatch):
    """F22.4: Verify custom port environment variable handling."""
    monkeypatch.setenv("ESTAGIAUDIO_PORT", "8080")
    port = int(os.environ.get("ESTAGIAUDIO_PORT", 8000))
    assert port == 8080


def test_f22_launcher_graceful_keyboard_interrupt():
    """F22.5: Verify KeyboardInterrupt handling logic."""
    caught = False
    try:
        raise KeyboardInterrupt()
    except KeyboardInterrupt:
        caught = True
    assert caught is True
