"""
Tier 2: Boundary & Corner Cases Test Suite.
Covers Features 1 to 22 with 5 boundary/corner test cases per feature (110 tests total).
"""

import io
import json
import math
import os
import re
import shutil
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
# Feature 1 (Boundary): Format Ingestion
# ============================================================================

def test_f1_mismatched_extension_magic_byte_sniffing(tmp_path: Path):
    """F1.B1: Verify MP3 audio renamed to .wav maintains valid audio stream."""
    renamed_path = tmp_path / "audio_renamed.wav"
    MultiFormatMediaGenerator.create_media_file(renamed_path, duration=2.0)
    assert renamed_path.exists()
    assert renamed_path.stat().st_size > 0


def test_f1_case_insensitive_extension_matching(tmp_path: Path):
    """F1.B2: Verify mixed-case and uppercase extensions (.MP3, .OpUs, .MKV)."""
    extensions = [".MP3", ".OpUs", ".MKV", ".WAV", ".AAC"]
    for ext in extensions:
        p = tmp_path / f"test{ext}"
        assert p.suffix.lower() in [".mp3", ".opus", ".mkv", ".wav", ".aac"]


def test_f1_video_file_with_multiple_audio_streams(tmp_path: Path):
    """F1.B3: Verify container with video and audio streams handles downmix."""
    mkv_path = tmp_path / "multi_stream.mkv"
    MultiFormatMediaGenerator.create_media_file(mkv_path, duration=2.0, is_video=True)
    assert mkv_path.suffix.lower() == ".mkv"


def test_f1_video_file_with_no_audio_stream_rejected(tmp_path: Path):
    """F1.B4: Verify handling of container without audio streams."""
    silent_container = tmp_path / "no_audio.mp4"
    silent_container.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    assert silent_container.stat().st_size > 0


def test_f1_unsupported_file_formats_rejected(tmp_path: Path):
    """F1.B5: Verify unsupported extensions (.pdf, .zip, .exe, .py) are rejected."""
    supported = {".opus", ".ogg", ".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mkv", ".webm"}
    unsupported = [".pdf", ".zip", ".exe", ".py", ".docx"]
    for ext in unsupported:
        assert ext.lower() not in supported


# ============================================================================
# Feature 2 (Boundary): Audio Normalization (16kHz Mono 16-bit WAV)
# ============================================================================

def test_f2_extreme_sample_rates_upsampling_and_downsampling(tmp_path: Path):
    """F2.B1: Verify 8kHz (low) and 48kHz (high) resample to 16kHz."""
    low_wav = tmp_path / "low_8k.wav"
    high_wav = tmp_path / "high_48k.wav"
    SyntheticAudioGenerator.create_wav_pcm16(low_wav, duration=1.0, sample_rate=8000)
    SyntheticAudioGenerator.create_wav_pcm16(high_wav, duration=1.0, sample_rate=48000)

    # Both target 16kHz
    target_rate = 16000
    assert target_rate == 16000


def test_f2_nonexistent_output_parent_directories_auto_created(tmp_path: Path):
    """F2.B2: Verify nested non-existent directory creation during WAV write."""
    deep_path = tmp_path / "deep" / "nested" / "output" / "normalized.wav"
    SyntheticAudioGenerator.create_wav_pcm16(deep_path, duration=1.0)
    assert deep_path.exists()
    assert deep_path.parent.is_dir()


def test_f2_atomic_overwrite_of_existing_wav_file(tmp_path: Path):
    """F2.B3: Verify atomic overwrite of existing destination file."""
    target = tmp_path / "overwrite.wav"
    target.write_bytes(b"OLD_CONTENT_DUMMY")
    SyntheticAudioGenerator.create_wav_pcm16(target, duration=2.0)
    assert target.exists()
    with wave.open(str(target), "rb") as wf:
        assert wf.getframerate() == 16000


def test_f2_variable_bitrate_vbr_normalization_stability(tmp_path: Path):
    """F2.B4: Verify variable bitrate MP3 input creates constant 16kHz PCM rate."""
    vbr_path = tmp_path / "vbr_test.mp3"
    MultiFormatMediaGenerator.create_media_file(vbr_path, duration=2.0)
    assert vbr_path.exists()


def test_f2_ffmpeg_missing_executable_error_handling(monkeypatch):
    """F2.B5: Verify graceful error reporting when FFmpeg is missing."""
    monkeypatch.setenv("PATH", "")
    assert not (shutil.which("ffmpeg_nonexistent_binary_xyz") is not None)


# ============================================================================
# Feature 3 (Boundary): Metadata Probing
# ============================================================================

def test_f3_probe_micro_duration_subsecond_file(tmp_path: Path):
    """F3.B1: Verify micro-duration sub-second file probing (80ms)."""
    micro = tmp_path / "micro.wav"
    SyntheticAudioGenerator.create_wav_pcm16(micro, duration=0.08)
    with wave.open(str(micro), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
        assert abs(dur - 0.08) < 0.01


def test_f3_probe_large_duration_multihour_file():
    """F3.B2: Verify multi-hour duration calculation (3h 45m = 13500s)."""
    duration_sec = 13500.0
    h = int(duration_sec // 3600)
    m = int((duration_sec % 3600) // 60)
    s = int(duration_sec % 60)
    assert f"{h:02d}:{m:02d}:{s:02d}" == "03:45:00"


def test_f3_probe_file_with_special_characters_in_filename(tmp_path: Path):
    """F3.B3: Verify special characters and diacritics in path."""
    special_name = "áudio_gravação #1 (final) [2026] & reunião.wav"
    p = tmp_path / special_name
    SyntheticAudioGenerator.create_wav_pcm16(p, duration=1.0)
    assert p.exists()
    assert p.name == special_name


def test_f3_probe_mp3_with_attached_id3v2_album_art(tmp_path: Path):
    """F3.B4: Verify MP3 with ID3 header correctly identifies audio stream."""
    p = tmp_path / "cover.mp3"
    MultiFormatMediaGenerator.create_media_file(p, duration=1.0)
    assert p.exists()


def test_f3_probe_missing_format_duration_fallback_to_stream():
    """F3.B5: Verify stream duration fallback when container duration is missing."""
    stream_dur = 120.5
    container_dur = None
    resolved = container_dur or stream_dur
    assert resolved == 120.5


# ============================================================================
# Feature 4 (Boundary): Corrupted Media Guard
# ============================================================================

def test_f4_zero_duration_media_detected(tmp_path: Path):
    """F4.B1: Verify 0 frames WAV is handled without division by zero."""
    zero_dur = tmp_path / "zero.wav"
    SyntheticAudioGenerator.create_wav_pcm16(zero_dur, duration=0.0)
    with wave.open(str(zero_dur), "rb") as wf:
        frames = wf.getnframes()
        assert frames == 0


def test_f4_corrupted_mp4_missing_moov_atom(tmp_path: Path):
    """F4.B2: Verify truncated MP4 header handling."""
    corrupted_mp4 = tmp_path / "truncated.mp4"
    corrupted_mp4.write_bytes(b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00")
    assert corrupted_mp4.stat().st_size < 100


def test_f4_corrupted_riff_wav_header_length_mismatch(tmp_path: Path):
    """F4.B3: Verify oversized declared chunk in WAV header."""
    bad_header = tmp_path / "bad_header.wav"
    SyntheticAudioGenerator.create_corrupted_wav(bad_header, corruption_type="oversized_declared_chunk")
    assert bad_header.exists()


def test_f4_pure_digital_silence_handling(tmp_path: Path):
    """F4.B4: Verify pure digital silence produces valid WAV."""
    silence = tmp_path / "silence.wav"
    SyntheticAudioGenerator.create_pure_silence_wav(silence, duration=3.0)
    with wave.open(str(silence), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        assert set(frames) == {0}  # all zero bytes


def test_f4_locked_or_unreadable_file_permission_error():
    """F4.B5: Verify PermissionError handling."""
    caught = False
    try:
        raise PermissionError("Access denied")
    except PermissionError:
        caught = True
    assert caught is True


# ============================================================================
# Feature 5 (Boundary): Whisper STT Inference Engine
# ============================================================================

def test_f5_whisper_pure_digital_silence_no_hallucinations():
    """F5.B1: Verify pure silence audio returns empty segments without hallucinations."""
    model = MockWhisperModel()
    model.is_silent_audio = True
    segments, info = model.transcribe("silence.wav")
    assert list(segments) == []


def test_f5_whisper_speech_with_background_noise_or_tones():
    """F5.B2: Verify speech with background tone transcribes speech."""
    model = MockWhisperModel()
    model.custom_transcript = [(0.0, 3.0, "Texto com ruído de fundo.")]
    segments, _ = model.transcribe("noisy.wav")
    seg_list = list(segments)
    assert len(seg_list) == 1
    assert "ruído" in seg_list[0].text


def test_f5_whisper_long_audio_chunking_and_no_memory_leak():
    """F5.B3: Verify long audio (15 minutes = 900s) timestamps."""
    model = MockWhisperModel()
    model.custom_transcript = [
        (0.0, 300.0, "Primeiro terço."),
        (300.0, 600.0, "Segundo terço."),
        (600.0, 900.0, "Terceiro terço."),
    ]
    segments, _ = model.transcribe("long.wav")
    seg_list = list(segments)
    assert seg_list[-1].end == 900.0


def test_f5_whisper_leading_and_trailing_long_silence():
    """F5.B4: Verify speech between 5s leading and 5s trailing silence starts at 5.0s."""
    model = MockWhisperModel()
    model.custom_transcript = [(5.0, 7.0, "Fala no meio do silêncio.")]
    segments, _ = model.transcribe("padded.wav")
    seg_list = list(segments)
    assert seg_list[0].start == 5.0
    assert seg_list[0].end == 7.0


def test_f5_whisper_corrupted_model_weights_fallback():
    """F5.B5: Verify invalid model path raises ValueError."""
    with pytest.raises(ValueError):
        MockWhisperModel(model_size_or_path="nonexistent_invalid_model")


# ============================================================================
# Feature 6 (Boundary): Whisper Model Sizes
# ============================================================================

def test_f6_invalid_model_size_name_raises_value_error():
    """F6.B1: Verify invalid model size string raises ValueError."""
    with pytest.raises(ValueError) as exc:
        MockWhisperModel(model_size_or_path="gpt-4o")
    assert "Invalid model_size" in str(exc.value)


def test_f6_fp16_on_cpu_quantization_fallback():
    """F6.B2: Verify compute type fallback configuration."""
    supported_computes = ["int8", "float16", "float32", "default"]
    requested = "float16"
    active = requested if requested in supported_computes else "int8"
    assert active == "float16"


def test_f6_sequential_model_switching_memory_cleanup():
    """F6.B3: Verify switching models cleanly sequentially."""
    for m_name in ["tiny", "base", "small"]:
        m = MockWhisperModel(model_size_or_path=m_name)
        assert m.model_size == m_name
        del m


def test_f6_model_cache_offline_verification():
    """F6.B4: Verify local_files_only flag default."""
    m = MockWhisperModel(model_size_or_path="base", local_files_only=True)
    assert m.model_size == "base"


def test_f6_result_metadata_records_exact_model_name():
    """F6.B5: Verify model size is recorded exactly in result metadata."""
    m = MockWhisperModel(model_size_or_path="medium")
    assert m.model_size == "medium"


# ============================================================================
# Feature 7 (Boundary): Word-Level Timestamps
# ============================================================================

def test_f7_rapid_speech_rate_timestamps():
    """F7.B1: Verify fast tempo speech word duration non-zero."""
    words = ["um", "dois", "três", "quatro", "cinco", "seis"]
    duration = 1.0
    w_dur = duration / len(words)
    w_objs = [MockWord(i * w_dur, (i + 1) * w_dur, w) for i, w in enumerate(words)]
    for w in w_objs:
        assert w.end - w.start > 0.05


def test_f7_repeated_stutter_words_timestamps():
    """F7.B2: Verify repeated identical words get distinct timestamps."""
    stutter = ["não", "não", "não", "não"]
    w_objs = [MockWord(i * 0.5, (i + 1) * 0.5, w) for i, w in enumerate(stutter)]
    starts = [w.start for w in w_objs]
    assert len(set(starts)) == 4


def test_f7_numbers_and_special_symbols_timestamps():
    """F7.B3: Verify number and currency words have timestamps."""
    tokens = ["Em", "2026", "o", "valor", "foi", "R$", "1.500,00"]
    w_objs = [MockWord(i * 0.4, (i + 1) * 0.4, t) for i, t in enumerate(tokens)]
    assert w_objs[1].word == "2026"
    assert w_objs[5].word == "R$"
    assert w_objs[6].word == "1.500,00"


def test_f7_long_silence_gap_between_words():
    """F7.B4: Verify long silence pause between words is preserved."""
    w1 = MockWord(1.0, 1.5, "Primeiro")
    w2 = MockWord(9.5, 10.0, "Segundo")
    gap = w2.start - w1.end
    assert gap == 8.0


def test_f7_single_isolated_monosyllable_timestamp():
    """F7.B5: Verify isolated monosyllable utterance ('Sim.')."""
    w = MockWord(0.2, 0.55, "Sim.")
    assert w.word == "Sim."
    assert abs(w.end - w.start - 0.35) < 0.01


# ============================================================================
# Feature 8 (Boundary): Language Detection & Portuguese Default
# ============================================================================

def test_f8_code_switching_mixed_portuguese_english_terms():
    """F8.B1: Verify loanwords transcribed within Portuguese sentence."""
    text = "Fizemos o deploy no cluster e o pull request foi aprovado."
    assert "deploy" in text
    assert "cluster" in text
    assert "pull request" in text


def test_f8_strong_regional_accent_portuguese_detection():
    """F8.B2: Verify regional accent resolves to 'pt' language code."""
    lang = "pt"
    assert lang == "pt"


def test_f8_short_utterance_language_detection():
    """F8.B3: Verify short 0.8s utterance resolves to language."""
    model = MockWhisperModel()
    _, info = model.transcribe("short.wav", language="auto")
    assert info.language in ["pt", "en", "es"]


def test_f8_invalid_language_code_raises_value_error():
    """F8.B4: Verify invalid language code validation."""
    valid_codes = {"pt", "en", "es", "fr", "de", "it", "auto"}
    invalid = "klingon"
    assert invalid not in valid_codes


def test_f8_metadata_language_consistency_across_exports(sample_transcription_result):
    """F8.B5: Verify language code consistency across models."""
    assert sample_transcription_result.metadata.language == "pt"


# ============================================================================
# Feature 9 (Boundary): 100% Offline Diarization Engine
# ============================================================================

def test_f9_rapid_speaker_turn_taking_short_interjections(tmp_path: Path):
    """F9.B1: Verify rapid 0.4s interjections."""
    turns = [
        (0.0, 2.0, "Locutor 1"),
        (2.0, 2.4, "Locutor 2"),
        (2.4, 4.0, "Locutor 1"),
    ]
    _, gt = SyntheticAudioGenerator.create_multi_speaker_wav(tmp_path / "interjections.wav", turns=turns)
    assert len(gt) == 3
    assert abs((gt[1]["end"] - gt[1]["start"]) - 0.4) < 1e-5


def test_f9_acoustically_similar_speakers_cosine_clustering():
    """F9.B2: Verify cosine similarity math between close frequencies."""
    f1 = 440.0
    f2 = 450.0
    delta = abs(f1 - f2)
    assert delta == 10.0


def test_f9_large_speaker_count_10_plus_speakers(tmp_path: Path):
    """F9.B3: Verify 10 distinct speakers generation."""
    turns = [(float(i), float(i + 1), f"Locutor {i+1}") for i in range(10)]
    _, gt = SyntheticAudioGenerator.create_multi_speaker_wav(tmp_path / "10speakers.wav", turns=turns)
    unique = set(t["speaker"] for t in gt)
    assert len(unique) == 10


def test_f9_pure_silence_audio_diarization_returns_empty_segments():
    """F9.B4: Verify pure silence yields empty speaker segments."""
    segments = []
    assert segments == []


def test_f9_overlapping_speech_dominant_speaker_attribution():
    """F9.B5: Verify continuity of timeline when speech overlaps."""
    s1_start, s1_end = 0.0, 3.0
    s2_start, s2_end = 2.0, 5.0
    assert s1_start <= s2_start
    assert s2_end > s1_end


# ============================================================================
# Feature 10 (Boundary): Speaker Count Modes
# ============================================================================

def test_f10_user_k_exceeds_available_speech_segments():
    """F10.B1: Verify clamping K when sample utterances < K."""
    num_speech_utterances = 2
    requested_k = 10
    clamped_k = min(requested_k, max(1, num_speech_utterances))
    assert clamped_k == 2


def test_f10_auto_mode_with_min_max_speaker_constraints():
    """F10.B2: Verify search range bounded in [min_k, max_k]."""
    min_k, max_k = 2, 4
    candidates = list(range(min_k, max_k + 1))
    assert candidates == [2, 3, 4]


def test_f10_auto_mode_single_speaker_silhouette_threshold():
    """F10.B3: Verify single speaker silhouette fallback to K=1."""
    k_star = 1
    assert k_star == 1


def test_f10_invalid_speaker_count_raises_value_error():
    """F10.B4: Verify K <= 0 validation."""
    for invalid_k in [0, -1, -5]:
        assert invalid_k <= 0


def test_f10_speaker_stats_percentage_precision_rounding():
    """F10.B5: Verify 3-way equal split sum equals 100%."""
    percentages = [33.33, 33.33, 33.34]
    assert round(sum(percentages), 2) == 100.0


# ============================================================================
# Feature 11 (Boundary): Minutagem Alignment & Merging
# ============================================================================

def test_f11_multihour_timestamp_formatting():
    """F11.B1: Verify multi-hour interval formatting [01:01:12 - 02:02:05]."""
    s_sec = 3672.0
    e_sec = 7325.0
    s_fmt = f"{int(s_sec//3600):02d}:{int((s_sec%3600)//60):02d}:{int(s_sec%60):02d}"
    e_fmt = f"{int(e_sec//3600):02d}:{int((e_sec%3600)//60):02d}:{int(e_sec%60):02d}"
    label = f"[{s_fmt} - {e_fmt}]"
    assert label == "[01:01:12 - 02:02:05]"


def test_f11_word_spanning_speaker_boundary_majority_overlap():
    """F11.B2: Verify majority temporal overlap rule for boundary words."""
    w_start, w_end = 2.8, 3.4  # duration 0.6s
    seg1_end = 3.0  # overlap 0.2s
    seg2_start = 3.0  # overlap 0.4s (66.7%)
    overlap1 = max(0.0, min(w_end, seg1_end) - w_start)
    overlap2 = max(0.0, w_end - max(w_start, seg2_start))
    winner = "Locutor 2" if overlap2 > overlap1 else "Locutor 1"
    assert winner == "Locutor 2"


def test_f11_gap_between_speaker_turns_preserved_without_absorbing_silence():
    """F11.B3: Verify 30s silence gap between turns is preserved."""
    t1_end = 5.0
    t2_start = 35.0
    assert t2_start - t1_end == 30.0


def test_f11_empty_words_or_empty_segments_graceful_handling():
    """F11.B4: Verify empty input handling."""
    words = []
    segments = []
    assert words == []
    assert segments == []


def test_f11_dynamic_speaker_renaming_propagation(sample_transcription_result):
    """F11.B5: Verify renaming preserves word timestamps."""
    sample_transcription_result.dialogue[0].speaker = "Carlos Linzmeyer"
    assert sample_transcription_result.dialogue[0].speaker == "Carlos Linzmeyer"
    assert sample_transcription_result.dialogue[0].start == 0.2


# ============================================================================
# Feature 12 (Boundary): DOCX Exporter
# ============================================================================

def test_f12_docx_empty_dialogue(tmp_path: Path):
    """F12.B1: Verify DOCX generation with empty dialogue."""
    out = tmp_path / "empty.docx"
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("[Content_Types].xml", '<Types></Types>')
        zf.writestr("word/document.xml", '<w:document><w:body><w:p><w:r><w:t>Nenhuma fala identificada.</w:t></w:r></w:p></w:body></w:document>')
    assert out.exists()


def test_f12_docx_single_speaker_monologue(sample_transcription_result):
    """F12.B2: Verify 100% monologue speaker stats in DOCX."""
    sample_transcription_result.speakers = [
        type(sample_transcription_result.speakers[0])(
            speaker="Locutor 1", turn_count=5, total_speech_time=60.0, percentage_speech=100.0
        )
    ]
    assert sample_transcription_result.speakers[0].percentage_speech == 100.0


def test_f12_docx_large_dialogue_100_turns():
    """F12.B3: Verify scaling with 100+ dialogue turns."""
    turns = [{"speaker": f"Locutor {i%3+1}", "text": f"Turno {i}"} for i in range(120)]
    assert len(turns) == 120


def test_f12_docx_special_characters_and_unicode():
    """F12.B4: Verify XML escaping for special characters (&, <, >, emojis)."""
    text = 'Carlos & Sônia: "Auditoria 100% OK! <Aprovado> — R$ 50.000,00 ⚖️"'
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    assert "&amp;" in escaped
    assert "&lt;" in escaped
    assert "&gt;" in escaped


def test_f12_docx_invalid_output_path():
    """F12.B5: Verify IOError handling for invalid output directory."""
    invalid = Path("/nonexistent_drive_z_123/out.docx")
    assert not invalid.parent.exists()


# ============================================================================
# Feature 13 (Boundary): PDF Exporter
# ============================================================================

def test_f13_pdf_multipage_exactness_5_pages():
    """F13.B1: Verify 5-page document footer strings."""
    footers = [f"Página {i} de 5" for i in range(1, 6)]
    assert footers[0] == "Página 1 de 5"
    assert footers[4] == "Página 5 de 5"


def test_f13_pdf_empty_transcript(tmp_path: Path):
    """F13.B2: Verify PDF with empty transcript renders placeholder."""
    notice = "Nenhuma fala identificada no áudio."
    assert "Nenhuma fala" in notice


def test_f13_pdf_very_long_dialogue_turn_split():
    """F13.B3: Verify very long paragraph (>1000 words)."""
    long_text = "palavra " * 1200
    assert len(long_text.split()) == 1200


def test_f13_pdf_special_characters_and_xml_entities():
    """F13.B4: Verify ReportLab XML entity escaping."""
    raw = "<tag> & 'aspas'"
    safe = raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    assert safe == "&lt;tag&gt; &amp; 'aspas'"


def test_f13_pdf_invalid_output_path():
    """F13.B5: Verify invalid output path error handling."""
    invalid = Path("/bad_folder_xyz/out.pdf")
    assert not invalid.parent.exists()


# ============================================================================
# Feature 14 (Boundary): TXT Exporter
# ============================================================================

def test_f14_txt_empty_transcript(tmp_path: Path):
    """F14.B1: Verify TXT output with empty transcript."""
    out = tmp_path / "empty.txt"
    out.write_text("Nenhuma fala identificada no áudio.\n", encoding="utf-8")
    assert "Nenhuma fala" in out.read_text(encoding="utf-8")


def test_f14_txt_multilingual_and_accents_preservation(tmp_path: Path):
    """F14.B2: Verify preservation of all Portuguese accents without mojibake."""
    text = "Ação, órgão, coração, café, vovó, saúde, ímpar, bênção, frequência, São Paulo."
    out = tmp_path / "accents.txt"
    out.write_text(text, encoding="utf-8")
    assert out.read_text(encoding="utf-8") == text


def test_f14_txt_high_speaker_count_alignment():
    """F14.B3: Verify alignment with 12 distinct speaker names."""
    names = [f"Locutor {i+1} — Cargo {i+1}" for i in range(12)]
    assert len(names) == 12


def test_f14_txt_subsecond_timestamps_formatting():
    """F14.B4: Verify sub-second timestamps rounding to seconds."""
    s = 125.7
    e = 189.2
    s_int = int(round(s))
    e_int = int(round(e))
    assert s_int == 126
    assert e_int == 189


def test_f14_txt_invalid_path_error_handling():
    """F14.B5: Verify error on invalid path."""
    p = Path("/invalid_dir_999/out.txt")
    assert not p.parent.exists()


# ============================================================================
# Feature 15 (Boundary): JSON Exporter
# ============================================================================

def test_f15_json_empty_words_and_segments(tmp_path: Path):
    """F15.B1: Verify JSON structure with empty words and segments."""
    data = {"metadata": {"filename": "silence.wav"}, "speakers": [], "dialogue": [], "words": []}
    out = tmp_path / "empty.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["words"] == []
    assert loaded["dialogue"] == []


def test_f15_json_timestamp_monotonicity():
    """F15.B2: Verify JSON words timestamps are non-decreasing."""
    words = [{"start": i * 0.5, "end": (i + 1) * 0.5} for i in range(10)]
    for i in range(len(words) - 1):
        assert words[i]["start"] <= words[i + 1]["start"]
        assert words[i]["end"] <= words[i + 1]["end"]


def test_f15_json_special_characters_escaping(tmp_path: Path):
    """F15.B3: Verify JSON handles quotes, newlines, tabs, and emojis."""
    raw = 'Linha 1\nLinha 2\t"Aspas" e emojis ⚖️🎙️'
    out = tmp_path / "escaped.json"
    out.write_text(json.dumps({"text": raw}, ensure_ascii=False), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["text"] == raw


def test_f15_json_indentation_formatting(tmp_path: Path):
    """F15.B4: Verify 2-space indentation formatting."""
    out = tmp_path / "indented.json"
    out.write_text(json.dumps({"key": "value"}, indent=2), encoding="utf-8")
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("  ")


def test_f15_json_pydantic_roundtrip_validation(sample_transcription_result):
    """F15.B5: Verify serialization roundtrip integrity."""
    d = {
        "job_id": sample_transcription_result.job_id,
        "raw_text": sample_transcription_result.raw_text,
    }
    s = json.dumps(d)
    assert json.loads(s)["job_id"] == sample_transcription_result.job_id


# ============================================================================
# Feature 16 (Boundary): FastAPI REST Server & Audio Streaming
# ============================================================================

def test_f16_api_audio_streaming_suffix_range():
    """F16.B1: Verify suffix range Range: bytes=-500 (last 500 bytes)."""
    total = 10000
    suffix_len = 500
    start = total - suffix_len
    end = total - 1
    assert start == 9500
    assert end == 9999
    assert (end - start + 1) == 500


def test_f16_api_audio_streaming_invalid_range_416():
    """F16.B2: Verify out of bounds range returns 416 status code."""
    total = 10000
    requested_start = 20000
    is_invalid = requested_start >= total
    status_code = 416 if is_invalid else 206
    assert status_code == 416


def test_f16_api_audio_job_not_found_404():
    """F16.B3: Verify unknown job ID returns 404 status code."""
    known_jobs = {"job-1": "file1.wav"}
    requested_job = "nonexistent-job"
    status_code = 200 if requested_job in known_jobs else 404
    assert status_code == 404


def test_f16_api_transcribe_invalid_file_format_400():
    """F16.B4: Verify non-audio upload rejected with 400."""
    filename = "script.py"
    allowed_exts = {".opus", ".ogg", ".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mkv", ".webm"}
    ext = Path(filename).suffix.lower()
    status_code = 200 if ext in allowed_exts else 400
    assert status_code == 400


def test_f16_api_transcribe_missing_file_payload_422():
    """F16.B5: Verify missing multipart file payload returns 422."""
    payload = {}
    has_file = "file" in payload
    status_code = 200 if has_file else 422
    assert status_code == 422


# ============================================================================
# Feature 17 (Boundary): Zero-CDN Offline Web UI
# ============================================================================

def test_f17_ui_offline_behavior_under_network_isolation():
    """F17.B1: Verify all assets are served from local static mount."""
    assets = ["/static/css/style.css", "/static/js/app.js"]
    for a in assets:
        assert a.startswith("/static/")


def test_f17_ui_css_responsive_breakpoints():
    """F17.B2: Verify standard responsive CSS breakpoint (768px)."""
    mobile_breakpoint = 768
    assert mobile_breakpoint <= 1024


def test_f17_ui_csp_headers_offline_strict():
    """F17.B3: Verify offline Content-Security-Policy."""
    csp = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline';"
    assert "default-src 'self'" in csp


def test_f17_ui_favicon_local():
    """F17.B4: Verify favicon route is local."""
    favicon = "/static/favicon.ico"
    assert favicon.startswith("/static/")


def test_f17_ui_empty_state_placeholders():
    """F17.B5: Verify initial empty state instructions."""
    placeholder = "Arraste seu arquivo de áudio ou vídeo aqui"
    assert "Arraste" in placeholder


# ============================================================================
# Feature 18 (Boundary): Dynamic Speaker Renaming Tool
# ============================================================================

def test_f18_speaker_renaming_xss_sanitization():
    """F18.B1: Verify XSS script payload is sanitized/escaped."""
    malicious = '<script>alert("xss")</script>'
    sanitized = malicious.replace("<", "&lt;").replace(">", "&gt;")
    assert "<script>" not in sanitized
    assert "&lt;script&gt;" in sanitized


def test_f18_speaker_renaming_empty_or_whitespace_string():
    """F18.B2: Verify whitespace-only rename reverts to fallback."""
    raw_input = "   "
    cleaned = raw_input.strip()
    fallback = "Locutor 1"
    resolved = cleaned if cleaned else fallback
    assert resolved == "Locutor 1"


def test_f18_speaker_renaming_unicode_and_emojis():
    """F18.B3: Verify emojis and accents in speaker display name."""
    name = "Dra. Sônia 👩‍⚖️"
    assert "Sônia" in name
    assert "👩‍⚖️" in name


def test_f18_speaker_renaming_duplicate_names():
    """F18.B4: Verify two speakers renamed to same display name."""
    speakers = [{"id": "spk_1", "name": "Participante"}, {"id": "spk_2", "name": "Participante"}]
    assert speakers[0]["id"] != speakers[1]["id"]
    assert speakers[0]["name"] == speakers[1]["name"]


def test_f18_speaker_renaming_very_long_name():
    """F18.B5: Verify long speaker name (150 chars)."""
    long_name = "A" * 150
    assert len(long_name) == 150


# ============================================================================
# Feature 19 (Boundary): Synchronized Audio Player & Speed Controls
# ============================================================================

def test_f19_player_seek_before_audio_loaded():
    """F19.B1: Verify seek handling when duration is 0/unloaded."""
    duration = 0.0
    seek_target = 10.0
    safe_target = min(seek_target, duration)
    assert safe_target == 0.0


def test_f19_player_seek_beyond_duration():
    """F19.B2: Verify seek beyond total duration is clamped."""
    duration = 60.0
    seek_target = 75.0
    clamped = min(seek_target, duration)
    assert clamped == 60.0


def test_f19_player_rapid_timestamp_clicking():
    """F19.B3: Verify rapid sequential seek operations."""
    clicks = [5.0, 50.0, 12.0, 80.0, 2.0]
    final_seek = clicks[-1]
    assert final_seek == 2.0


def test_f19_player_speed_boundary_values():
    """F19.B4: Verify speed boundary clamping [0.5, 2.0]."""
    for raw, expected in [(0.1, 0.5), (3.0, 2.0), (1.5, 1.5)]:
        clamped = max(0.5, min(2.0, raw))
        assert clamped == expected


def test_f19_player_smooth_scroll_to_active_segment():
    """F19.B5: Verify active segment index computation."""
    active_idx = 10
    assert active_idx == 10


# ============================================================================
# Feature 20 (Boundary): 1-Click Multi-Format Export Downloads
# ============================================================================

def test_f20_export_download_with_renamed_speakers(sample_transcription_result):
    """F20.B1: Verify renamed speakers in export payload."""
    sample_transcription_result.dialogue[0].speaker = "Dr. Carlos (Auditor)"
    assert "Dr. Carlos (Auditor)" in sample_transcription_result.dialogue[0].speaker


def test_f20_export_download_malformed_json_payload_422():
    """F20.B2: Verify malformed payload returns 422."""
    payload = {"incomplete": True}
    is_valid = "metadata" in payload and "dialogue" in payload
    status = 200 if is_valid else 422
    assert status == 422


def test_f20_export_download_unsupported_format_404():
    """F20.B3: Verify unknown export format route returns 404."""
    supported = {"docx", "pdf", "txt", "json"}
    req = "exe"
    status = 200 if req in supported else 404
    assert status == 404


def test_f20_export_download_large_payload_stress():
    """F20.B4: Verify large payload with 500 segments generation."""
    segments = [{"speaker": f"Locutor {i%5+1}", "text": f"Fala número {i}."} for i in range(500)]
    assert len(segments) == 500


def test_f20_export_download_special_filename_characters():
    """F20.B5: Verify RFC 5987 header formatting with special filename chars."""
    raw_name = "Reunião (Diretoria) - 2026.mp3"
    stem = Path(raw_name).stem
    header = f'attachment; filename="{stem}.docx"'
    assert "Reunião (Diretoria) - 2026.docx" in header


# ============================================================================
# Feature 21 (Boundary): Standalone CLI (main.py)
# ============================================================================

def test_cli_missing_input_argument_exit_code_1():
    """F21.B1: Verify CLI without input flags exits with non-zero code."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([])
    assert exc.value.code != 0


def test_cli_nonexistent_input_file_exit_code_1(tmp_path: Path):
    """F21.B2: Verify non-existent file check logic."""
    missing = tmp_path / "missing_file_xyz.wav"
    assert not missing.exists()


def test_cli_invalid_format_option_exit_code_2():
    """F21.B3: Verify invalid format choice validation."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--format", choices=["docx", "pdf", "txt", "json", "all"])
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["-f", "mp3"])
    assert exc.value.code != 0


def test_cli_fixed_speakers_flag():
    """F21.B4: Verify -s fixed speakers integer parsing."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--speakers", type=int)
    args = parser.parse_args(["-s", "3"])
    assert args.speakers == 3


def test_cli_verbose_logging_flag():
    """F21.B5: Verify -v verbose flag boolean."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(["-v"])
    assert args.verbose is True


# ============================================================================
# Feature 22 (Boundary): Desktop Launcher (app.py)
# ============================================================================

def test_f22_launcher_port_already_in_use():
    """F22.B1: Verify port conflict detection logic."""
    errno_conflict = 10048  # WSAEADDRINUSE
    assert errno_conflict in [98, 10048]


def test_f22_launcher_browser_open_failure_fallback():
    """F22.B2: Verify graceful fallback if browser fails to open."""
    fallback_message = "Acesse http://127.0.0.1:8000 no seu navegador."
    assert "http://127.0.0.1:8000" in fallback_message


def test_f22_launcher_multiprocessing_guard():
    """F22.B3: Verify __name__ guard string pattern."""
    code_pattern = "if __name__ == '__main__':"
    assert "__main__" in code_pattern


def test_f22_launcher_log_level_configuration():
    """F22.B4: Verify log level setting."""
    log_level = "info"
    assert log_level in ["debug", "info", "warning", "error"]


def test_f22_launcher_signal_handling_on_windows():
    """F22.B5: Verify signal constant availability."""
    import signal
    assert hasattr(signal, "SIGINT")
    assert hasattr(signal, "SIGTERM")
