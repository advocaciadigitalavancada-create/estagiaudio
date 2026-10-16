"""
tests.unit.test_adversarial_alignment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Adversarial and stress-testing test suite for Milestone 2:
Minutagem & Word-Speaker Alignment pipeline.

Empirical verification harness targeting:
- Word timestamps alignment with empty word lists, single word, 10,000 words.
- Words spanning speaker boundaries, words in non-speech intervals.
- Formatting checks: strict regex matching ^\\[\\d{2}:\\d{2}:\\d{2} - \\d{2}:\\d{2}:\\d{2}\\]$.
- Dialogue block merging: speaker turn aggregation, speaker statistics computation
  (percentage sums to ~100%, total speech time non-negative, start <= end).
- Resilience on degenerate and malformed inputs.
"""

import math
import re
from typing import List
import pytest

from estagiaudio.alignment.aligner import (
    SpeechAligner,
    build_transcription_result,
)
from estagiaudio.alignment.minutagem import (
    format_interval,
    format_seconds_to_hhmmss,
)
from estagiaudio.diarization.cluster import DiarizationSegment
from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.transcription.timestamp import (
    extract_all_word_timestamps,
    extract_word_timestamps_from_segment,
    normalize_word_timestamp,
)

MINUTAGEM_REGEX = re.compile(r"^\[\d{2}:\d{2}:\d{2} - \d{2}:\d{2}:\d{2}\]$")


class TestAdversarialMinutagemRegex:
    """Stress testing for format_seconds_to_hhmmss and format_interval."""

    @pytest.mark.parametrize(
        "start,end",
        [
            (0.0, 0.0),
            (0.0, 5.0),
            (83.0, 105.0),
            (0.499, 0.501),
            (59.9, 60.1),
            (3599.0, 3601.0),
            (7199.9, 7200.0),
            (359990.0, 359999.0),  # 99:59:50 to 99:59:59 (< 100 hours)
            (-5.0, 10.0),          # Negative start clamped to 0
            (100.0, 50.0),         # Start > end
        ],
    )
    def test_minutagem_interval_regex_strict_match(self, start, end):
        formatted = format_interval(start, end)
        assert MINUTAGEM_REGEX.match(formatted) is not None, (
            f"format_interval({start}, {end}) returned '{formatted}', which fails regex {MINUTAGEM_REGEX.pattern}"
        )

    def test_minutagem_boundary_rounding(self):
        assert format_seconds_to_hhmmss(0.4) == "00:00:00"
        assert format_seconds_to_hhmmss(0.5) == "00:00:01"
        assert format_seconds_to_hhmmss(59.4) == "00:00:59"
        assert format_seconds_to_hhmmss(59.5) == "00:01:00"
        assert format_seconds_to_hhmmss(3599.5) == "01:00:00"


class TestAdversarialWordSpeakerAlignment:
    """Stress testing for SpeechAligner.align_words_to_speakers."""

    def test_align_empty_words_list(self):
        aligner = SpeechAligner()
        segments = [
            DiarizationSegment(start=0.0, end=5.0, speaker="Locutor 1"),
        ]
        result = aligner.align_words_to_speakers([], segments)
        assert result == []

    def test_align_empty_segments_fallback_to_locutor_1(self):
        aligner = SpeechAligner()
        words = [
            WordTimestamp(word="Palavra", original="Palavra", start=1.0, end=2.0),
        ]
        result = aligner.align_words_to_speakers(words, [])
        assert len(result) == 1
        assert result[0] == (words[0], "Locutor 1")

    def test_align_single_word(self):
        aligner = SpeechAligner()
        word = WordTimestamp(word="Olá", original="Olá", start=1.5, end=2.0)
        segments = [
            DiarizationSegment(start=0.0, end=1.0, speaker="Locutor 1"),
            DiarizationSegment(start=1.2, end=3.0, speaker="Locutor 2"),
        ]
        result = aligner.align_words_to_speakers([word], segments)
        assert len(result) == 1
        assert result[0][1] == "Locutor 2"

    def test_align_word_spanning_speaker_boundary_arbitration(self):
        """Word overlaps 1.2s with Locutor 1 and 0.8s with Locutor 2 -> assigned to Locutor 1."""
        aligner = SpeechAligner()
        word = WordTimestamp(word="transição", original="transição", start=1.0, end=3.0)
        segments = [
            DiarizationSegment(start=0.0, end=2.2, speaker="Locutor 1"),  # Overlap: [1.0, 2.2] = 1.2s
            DiarizationSegment(start=2.2, end=5.0, speaker="Locutor 2"),  # Overlap: [2.2, 3.0] = 0.8s
        ]
        result = aligner.align_words_to_speakers([word], segments)
        assert len(result) == 1
        assert result[0][1] == "Locutor 1"

    def test_align_word_in_non_speech_gap_nearest_midpoint(self):
        """Word in silence gap [3.0, 3.5] (midpoint 3.25) -> closer to [0.0, 2.0] (mid 1.0, d=2.25) than [6.0, 8.0] (mid 7.0, d=3.75)."""
        aligner = SpeechAligner()
        word = WordTimestamp(word="silêncio", original="silêncio", start=3.0, end=3.5)
        segments = [
            DiarizationSegment(start=0.0, end=2.0, speaker="Locutor 1"),
            DiarizationSegment(start=6.0, end=8.0, speaker="Locutor 2"),
        ]
        result = aligner.align_words_to_speakers([word], segments)
        assert len(result) == 1
        assert result[0][1] == "Locutor 1"

    def test_align_10000_words_stress(self):
        """Stress test with 10,000 words across 50 alternating speaker segments."""
        aligner = SpeechAligner()
        segments = []
        for i in range(50):
            spk = f"Locutor {(i % 3) + 1}"
            segments.append(DiarizationSegment(start=i * 20.0, end=(i + 1) * 20.0, speaker=spk))

        words = []
        for j in range(10000):
            t_start = j * 0.1
            t_end = t_start + 0.08
            words.append(
                WordTimestamp(
                    word=f"w{j}",
                    original=f"w{j}",
                    start=t_start,
                    end=t_end,
                )
            )

        assigned = aligner.align_words_to_speakers(words, segments)
        assert len(assigned) == 10000
        assert all(isinstance(spk, str) and spk.startswith("Locutor") for _, spk in assigned)


class TestAdversarialDialogueBlockConsolidation:
    """Stress testing for SpeechAligner.consolidate_dialogue_blocks."""

    def test_consolidate_empty_assigned_words(self):
        aligner = SpeechAligner()
        blocks = aligner.consolidate_dialogue_blocks([])
        assert blocks == []

    def test_consolidate_single_word(self):
        aligner = SpeechAligner()
        word = WordTimestamp(word="Único", original="Único", start=1.0, end=1.5)
        blocks = aligner.consolidate_dialogue_blocks([(word, "Locutor 1")])
        assert len(blocks) == 1
        assert blocks[0].speaker == "Locutor 1"
        assert blocks[0].start == 1.0
        assert blocks[0].end == 1.5
        assert blocks[0].text == "Único"
        assert MINUTAGEM_REGEX.match(blocks[0].timestamp_display)

    def test_consolidate_splits_on_max_words_per_block(self):
        aligner = SpeechAligner(max_words_per_block=10)
        assigned = [
            (WordTimestamp(word=f"word{i}", original=f"word{i}", start=i * 0.5, end=i * 0.5 + 0.4), "Locutor 1")
            for i in range(25)
        ]
        blocks = aligner.consolidate_dialogue_blocks(assigned)
        # 25 words split into blocks of at most 10 words -> 10 + 10 + 5 = 3 blocks
        assert len(blocks) == 3
        assert len(blocks[0].words) == 10
        assert len(blocks[1].words) == 10
        assert len(blocks[2].words) == 5
        assert all(b.speaker == "Locutor 1" for b in blocks)
        for b in blocks:
            assert b.start <= b.end
            assert MINUTAGEM_REGEX.match(b.timestamp_display)

    def test_consolidate_splits_on_pause_threshold(self):
        aligner = SpeechAligner(pause_threshold=2.0)
        assigned = [
            (WordTimestamp(word="Antes", original="Antes", start=0.0, end=1.0), "Locutor 1"),
            (WordTimestamp(word="Depois", original="Depois", start=3.5, end=4.5), "Locutor 1"),
        ]
        blocks = aligner.consolidate_dialogue_blocks(assigned)
        assert len(blocks) == 2
        assert blocks[0].text == "Antes"
        assert blocks[0].start == 0.0
        assert blocks[0].end == 1.0
        assert blocks[1].text == "Depois"
        assert blocks[1].start == 3.5
        assert blocks[1].end == 4.5

    def test_consolidate_timestamp_monotonicity(self):
        aligner = SpeechAligner()
        assigned = [
            (WordTimestamp(word="A", original="A", start=0.0, end=1.0), "Locutor 1"),
            (WordTimestamp(word="B", original="B", start=1.2, end=2.0), "Locutor 2"),
            (WordTimestamp(word="C", original="C", start=2.1, end=3.0), "Locutor 1"),
        ]
        blocks = aligner.consolidate_dialogue_blocks(assigned)
        assert len(blocks) == 3
        for b in blocks:
            assert b.start <= b.end
            assert MINUTAGEM_REGEX.match(b.timestamp_display)


class TestAdversarialSpeakerStats:
    """Stress testing for SpeechAligner.calculate_speaker_stats."""

    def test_speaker_stats_empty_blocks(self):
        aligner = SpeechAligner()
        stats = aligner.calculate_speaker_stats([])
        assert stats == []

    def test_speaker_stats_single_speaker_100_percent(self):
        aligner = SpeechAligner()
        blocks = [
            DialogueBlock(
                speaker="Locutor 1",
                start=0.0,
                end=10.0,
                timestamp_display="[00:00:00 - 00:00:10]",
                text="Texto",
            )
        ]
        stats = aligner.calculate_speaker_stats(blocks)
        assert len(stats) == 1
        assert stats[0].speaker == "Locutor 1"
        assert stats[0].turn_count == 1
        assert stats[0].total_speech_time == 10.0
        assert stats[0].percentage_speech == 100.0

    def test_speaker_stats_multi_speaker_sum_to_100(self):
        aligner = SpeechAligner()
        blocks = [
            DialogueBlock(speaker="Locutor 1", start=0.0, end=30.0, timestamp_display="[00:00:00 - 00:00:30]", text="1"),
            DialogueBlock(speaker="Locutor 2", start=30.0, end=50.0, timestamp_display="[00:00:30 - 00:00:50]", text="2"),
            DialogueBlock(speaker="Locutor 3", start=50.0, end=100.0, timestamp_display="[00:00:50 - 00:01:40]", text="3"),
        ]
        stats = aligner.calculate_speaker_stats(blocks)
        assert len(stats) == 3
        total_time = sum(s.total_speech_time for s in stats)
        assert total_time == 100.0
        total_pct = sum(s.percentage_speech for s in stats)
        assert math.isclose(total_pct, 100.0, abs_tol=0.1)
        assert all(s.total_speech_time >= 0.0 for s in stats)

    def test_speaker_stats_zero_duration_speech_no_crash(self):
        aligner = SpeechAligner()
        blocks = [
            DialogueBlock(speaker="Locutor 1", start=5.0, end=5.0, timestamp_display="[00:00:05 - 00:00:05]", text="zero"),
        ]
        stats = aligner.calculate_speaker_stats(blocks)
        assert len(stats) == 1
        assert stats[0].total_speech_time == 0.0
        assert stats[0].percentage_speech == 0.0


class TestAdversarialTimestampNormalizer:
    """Stress testing for normalize_word_timestamp and extract_word_timestamps."""

    def test_normalize_degenerate_inputs(self):
        # Negative start/end
        w1 = normalize_word_timestamp(word="teste", start=-10.0, end=-5.0, probability=-0.5)
        assert w1.start == 0.0
        assert w1.end == 0.0
        assert w1.probability == 0.0

        # Inverted start and end (end < start)
        w2 = normalize_word_timestamp(word="invertido", start=10.0, end=5.0, probability=1.5)
        assert w2.start == 10.0
        assert w2.end == 10.0
        assert w2.probability == 1.0

        # None original
        w3 = normalize_word_timestamp(word="palavra", original=None)
        assert w3.word == "palavra"
        assert w3.original == "palavra"

    def test_extract_all_word_timestamps_monotonicity_guard(self):
        """Ensure out-of-order segment words are globally clamped to non-decreasing timestamps."""
        segments = [
            {"start": 0.0, "end": 2.0, "words": [{"word": "A", "start": 0.0, "end": 1.0}, {"word": "B", "start": 0.5, "end": 1.5}]},
            {"start": 1.0, "end": 3.0, "words": [{"word": "C", "start": 0.8, "end": 2.5}]},  # Starts before segment 1 ends
        ]
        all_words = extract_all_word_timestamps(segments)
        assert len(all_words) == 3
        for i in range(1, len(all_words)):
            assert all_words[i].start >= all_words[i - 1].start
            assert all_words[i].end >= all_words[i].start


class TestAdversarialBuildTranscriptionResult:
    """Stress testing for build_transcription_result factory."""

    def test_build_result_degenerate_empty(self):
        meta = TranscriptionMetadata(
            filename="vazio.wav",
            duration_seconds=0.0,
            formatted_duration="00:00:00",
            language="pt",
            model_size="tiny",
            speakers_detected=0,
        )
        res = build_transcription_result(
            job_id="job-empty",
            metadata=meta,
            words=[],
            speaker_segments=[],
        )
        assert isinstance(res, TranscriptionResult)
        assert res.dialogue == []
        assert res.speakers == []
        assert res.words == []
        assert res.raw_text == ""
        assert res.metadata.speakers_detected == 0

    def test_build_result_full_pipeline_roundtrip(self):
        meta = TranscriptionMetadata(
            filename="debate.mp3",
            duration_seconds=120.0,
            formatted_duration="00:02:00",
            language="pt",
            model_size="base",
            speakers_detected=0,
        )
        words = [
            WordTimestamp(word="Boa", original="Boa", start=0.0, end=0.4),
            WordTimestamp(word="tarde", original="tarde,", start=0.5, end=0.9),
            WordTimestamp(word="como", original="como", start=1.0, end=1.3),
            WordTimestamp(word="vai?", original="vai?", start=1.4, end=1.8),
            WordTimestamp(word="Tudo", original="Tudo", start=5.0, end=5.4),
            WordTimestamp(word="ótimo.", original="ótimo.", start=5.5, end=6.0),
        ]
        segments = [
            DiarizationSegment(start=0.0, end=3.0, speaker="Locutor 1"),
            DiarizationSegment(start=4.5, end=7.0, speaker="Locutor 2"),
        ]
        res = build_transcription_result(
            job_id="job-roundtrip",
            metadata=meta,
            words=words,
            speaker_segments=segments,
            pause_threshold=2.0,
        )
        assert res.job_id == "job-roundtrip"
        assert len(res.dialogue) == 2
        assert res.dialogue[0].speaker == "Locutor 1"
        assert res.dialogue[0].text == "Boa tarde, como vai?"
        assert res.dialogue[0].timestamp_display == "[00:00:00 - 00:00:02]"
        assert res.dialogue[1].speaker == "Locutor 2"
        assert res.dialogue[1].text == "Tudo ótimo."
        assert res.dialogue[1].timestamp_display == "[00:00:05 - 00:00:06]"
        assert len(res.speakers) == 2
        assert res.metadata.speakers_detected == 2
        
        # Verify JSON serializability
        json_dict = res.to_json_dict()
        assert json_dict["job_id"] == "job-roundtrip"
        assert len(json_dict["dialogue"]) == 2
