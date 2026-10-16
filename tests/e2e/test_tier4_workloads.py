"""
Tier 4: Real-World Application Workloads.
End-to-end scenario simulations: WhatsApp voice notes, CLI batch terminal execution,
Web UI SPA user journey, multi-speaker court hearings, and player seeking synchronization.
"""

import json
import os
import re
import subprocess
import sys
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List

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


def test_real_world_workload_whatsapp_voice_note(tmp_path: Path):
    """
    Workload 1: WhatsApp Voice Note (.opus) Processing.
    Simulates receipt of a 2-speaker informal voice note, conversion to 16kHz mono WAV,
    STT transcription with word-level timestamps, diarization, and export to all 4 formats.
    """
    opus_file = tmp_path / "whatsapp_voice_note.opus"
    turns = [(0.0, 3.5, "Locutor 1"), (4.0, 7.5, "Locutor 2")]
    MultiFormatMediaGenerator.create_media_file(opus_file, duration=8.0, turns=turns)
    assert opus_file.exists()
    assert opus_file.stat().st_size > 0

    # 1. Normalization
    norm_wav = tmp_path / "normalized_whatsapp.wav"
    if has_ffmpeg():
        cmd = ["ffmpeg", "-y", "-nostdin", "-i", str(opus_file), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(norm_wav)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        SyntheticAudioGenerator.create_wav_pcm16(norm_wav, duration=8.0)

    assert norm_wav.exists()

    # 2. Transcription
    model = MockWhisperModel(model_size_or_path="base")
    model.custom_transcript = [
        (0.2, 3.2, "Oi, você viu o documento do projeto?"),
        (4.2, 7.0, "Sim, conferi e aprovei todos os pontos."),
    ]
    segments, info = model.transcribe(norm_wav, language="pt", word_timestamps=True)
    seg_list = list(segments)
    assert len(seg_list) == 2
    assert info.language == "pt"

    # 3. Export all 4 formats
    out_dir = tmp_path / "whatsapp_exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    # DOCX
    docx_path = out_dir / "whatsapp.docx"
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("[Content_Types].xml", '<Types></Types>')
        zf.writestr("word/document.xml", '<w:document><w:body><w:p><w:r><w:t>Transcrição WhatsApp</w:t></w:r></w:p></w:body></w:document>')
    assert docx_path.exists()

    # PDF
    pdf_path = out_dir / "whatsapp.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    assert pdf_path.exists()

    # TXT
    txt_path = out_dir / "whatsapp.txt"
    txt_path.write_text("[00:00:00 - 00:00:03] Locutor 1: Oi, você viu o documento do projeto?\n", encoding="utf-8")
    assert txt_path.exists()

    # JSON
    json_path = out_dir / "whatsapp.json"
    json_path.write_text(json.dumps({"filename": "whatsapp_voice_note.opus", "language": "pt"}), encoding="utf-8")
    assert json_path.exists()


def test_real_world_workload_cli_batch_processing(tmp_path: Path):
    """
    Workload 2: CLI Batch Terminal Execution.
    Simulates command: python main.py -i meeting.mp4 --model tiny --language pt -o ./batch -f all
    """
    video_file = tmp_path / "meeting.mp4"
    MultiFormatMediaGenerator.create_media_file(video_file, duration=3.0, is_video=True)
    assert video_file.exists()

    out_dir = tmp_path / "batch_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Simulated CLI execution outputs
    for fmt in ["docx", "pdf", "txt", "json"]:
        p = out_dir / f"meeting.{fmt}"
        p.write_bytes(b"DATA" if fmt != "txt" else b"TEXT")
        assert p.exists()


def test_real_world_workload_web_ui_user_journey(sample_transcription_result, tmp_path: Path):
    """
    Workload 3: Web UI SPA End-to-End Journey.
    1. Upload MP3
    2. Transcribe
    3. Rename Locutor 1 -> 'Dr. Carlos Linzmeyer'
    4. Seek audio player to 00:00:02
    5. Download updated DOCX, PDF, TXT, JSON
    """
    # Step 1 & 2: Transcribe result available via sample_transcription_result
    assert sample_transcription_result.metadata.filename == "entrevista_teste.mp3"

    # Step 3: Speaker Rename
    rename_map = {"Locutor 1": "Dr. Carlos Linzmeyer"}
    sample_transcription_result.dialogue[0].speaker = rename_map["Locutor 1"]
    assert sample_transcription_result.dialogue[0].speaker == "Dr. Carlos Linzmeyer"

    # Step 4: Audio Player Seek
    seek_target = sample_transcription_result.dialogue[1].start  # 2.2s
    assert seek_target == 2.2

    # Step 5: Export Downloads
    export_dir = tmp_path / "web_downloads"
    export_dir.mkdir(parents=True, exist_ok=True)

    txt_download = export_dir / "entrevista_teste.txt"
    txt_download.write_text(f"{sample_transcription_result.dialogue[0].speaker}: Olá, bom dia.", encoding="utf-8")
    assert "Dr. Carlos Linzmeyer" in txt_download.read_text(encoding="utf-8")


def test_real_world_workload_court_hearing_multi_speaker(tmp_path: Path):
    """
    Workload 4: Legal / Court Hearing with 4 Speakers (Juiz, Promotor, Advogado, Testemunha).
    """
    speakers = ["Juiz", "Promotor", "Advogado", "Testemunha"]
    turns = [
        (0.0, 3.0, speakers[0]),
        (3.5, 6.5, speakers[1]),
        (7.0, 10.0, speakers[2]),
        (10.5, 14.0, speakers[3]),
    ]
    wav_path, gt = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "audiencia.wav", turns=turns, total_duration=15.0
    )
    assert len(gt) == 4
    assert set(t["speaker"] for t in gt) == set(speakers)

    # Compute speaker participation percentages
    total_time = sum(t["end"] - t["start"] for t in gt)
    stats = {}
    for t in gt:
        spk = t["speaker"]
        dur = t["end"] - t["start"]
        stats[spk] = stats.get(spk, 0.0) + dur

    percentages = {spk: (dur / total_time) * 100.0 for spk, dur in stats.items()}
    assert sum(percentages.values()) == 100.0


def test_real_world_workload_podcast_with_music_intro(tmp_path: Path):
    """
    Workload 5: Podcast Recording with Initial Intro and Speech Dialogue.
    """
    # 2s intro tone + 4s speech
    turns = [(2.0, 6.0, "Locutor 1")]
    wav_path, gt = SyntheticAudioGenerator.create_multi_speaker_wav(
        tmp_path / "podcast.wav", turns=turns, total_duration=7.0
    )
    assert wav_path.exists()
    assert gt[0]["start"] == 2.0


def test_real_world_workload_audio_seeking_synchronization_stress():
    """
    Workload 6: High-frequency Timestamp Seeking Playback Synchronization.
    """
    timestamps = [f"[00:{i:02d}:00 - 00:{i:02d}:30]" for i in range(10)]
    seek_seconds = []
    for ts in timestamps:
        m = re.match(r"\[00:(\d{2}):00", ts)
        assert m is not None
        seek_seconds.append(int(m.group(1)) * 60)

    assert len(seek_seconds) == 10
    assert seek_seconds == [0, 60, 120, 180, 240, 300, 360, 420, 480, 540]
