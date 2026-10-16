"""
tests.unit.test_alignment
~~~~~~~~~~~~~~~~~~~~~~~~~
Unit test suite for word-to-speaker alignment, minutagem formatting,
dialogue block consolidation, and SpeakerStats computation.
"""

import pytest

from estagiaudio.alignment.aligner import SpeechAligner, build_transcription_result
from estagiaudio.alignment.minutagem import format_interval, format_seconds_to_hhmmss
from estagiaudio.diarization.cluster import DiarizationSegment
from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)


class TestMinutagemFormatting:
    """Tests for format_seconds_to_hhmmss and format_interval."""

    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (0.0, "00:00:00"),
            (0.4, "00:00:00"),
            (0.6, "00:00:01"),
            (45.2, "00:00:45"),
            (125.0, "00:02:05"),
            (3665.0, "01:01:05"),
            (7322.0, "02:02:02"),
            (-10.0, "00:00:00"),
            (360000.0, "100:00:00"),
        ],
    )
    def test_format_seconds_to_hhmmss(self, seconds, expected):
        assert format_seconds_to_hhmmss(seconds) == expected

    @pytest.mark.parametrize(
        "start,end,expected",
        [
            (0.0, 5.0, "[00:00:00 - 00:00:05]"),
            (74.2, 95.8, "[00:01:14 - 00:01:36]"),
            (3665.0, 3720.0, "[01:01:05 - 01:02:00]"),
        ],
    )
    def test_format_interval(self, start, end, expected):
        assert format_interval(start, end) == expected


class TestSpeechAligner:
    """Tests for SpeechAligner word mapping and dialogue consolidation."""

    def test_align_words_to_speakers_overlap(self):
        words = [
            WordTimestamp(word="Olá", original="Olá", start=0.0, end=1.0),
            WordTimestamp(word="mundo", original="mundo", start=1.2, end=2.0),
            WordTimestamp(word="Resposta", original="Resposta", start=3.0, end=4.0),
        ]
        segments = [
            DiarizationSegment(start=0.0, end=2.5, speaker="Locutor 1"),
            DiarizationSegment(start=2.8, end=5.0, speaker="Locutor 2"),
        ]

        aligner = SpeechAligner()
        assigned = aligner.align_words_to_speakers(words, segments)

        assert len(assigned) == 3
        assert assigned[0][1] == "Locutor 1"
        assert assigned[1][1] == "Locutor 1"
        assert assigned[2][1] == "Locutor 2"

    def test_align_words_gap_nearest_speaker(self):
        words = [
            WordTimestamp(word="Palavra", original="Palavra", start=2.4, end=2.6),
        ]
        # Segments far away
        segments = [
            DiarizationSegment(start=0.0, end=2.0, speaker="Locutor 1"),
            DiarizationSegment(start=5.0, end=7.0, speaker="Locutor 2"),
        ]
        aligner = SpeechAligner()
        assigned = aligner.align_words_to_speakers(words, segments)
        # Midpoint 2.5 is closer to (0+2)/2=1.0 (dist 1.5) than (5+7)/2=6.0 (dist 3.5)
        assert assigned[0][1] == "Locutor 1"

    def test_align_empty_words_and_empty_segments(self):
        aligner = SpeechAligner()
        assert aligner.align_words_to_speakers([], []) == []

        words = [WordTimestamp(word="Teste", original="Teste", start=0.0, end=1.0)]
        assigned = aligner.align_words_to_speakers(words, [])
        assert assigned == [(words[0], "Locutor 1")]

    def test_consolidate_dialogue_blocks_on_speaker_change(self):
        assigned = [
            (WordTimestamp(word="Olá", original="Olá", start=0.0, end=0.8), "Locutor 1"),
            (WordTimestamp(word="Carlos.", original="Carlos.", start=0.9, end=1.5), "Locutor 1"),
            (WordTimestamp(word="Bom", original="Bom", start=1.8, end=2.2), "Locutor 2"),
            (WordTimestamp(word="dia.", original="dia.", start=2.3, end=2.8), "Locutor 2"),
        ]
        aligner = SpeechAligner()
        blocks = aligner.consolidate_dialogue_blocks(assigned)

        assert len(blocks) == 2
        assert blocks[0].speaker == "Locutor 1"
        assert blocks[0].text == "Olá Carlos."
        assert blocks[0].timestamp_display == "[00:00:00 - 00:00:02]"
        assert blocks[1].speaker == "Locutor 2"
        assert blocks[1].text == "Bom dia."
        assert blocks[1].timestamp_display == "[00:00:02 - 00:00:03]"

    def test_consolidate_dialogue_blocks_on_pause_threshold(self):
        assigned = [
            (WordTimestamp(word="Antes", original="Antes", start=0.0, end=1.0), "Locutor 1"),
            # 3-second pause (>= 2.0s)
            (WordTimestamp(word="Depois", original="Depois", start=4.0, end=5.0), "Locutor 1"),
        ]
        aligner = SpeechAligner(pause_threshold=2.0)
        blocks = aligner.consolidate_dialogue_blocks(assigned)

        assert len(blocks) == 2
        assert blocks[0].speaker == "Locutor 1"
        assert blocks[0].text == "Antes"
        assert blocks[1].speaker == "Locutor 1"
        assert blocks[1].text == "Depois"

    def test_calculate_speaker_stats_percentages(self):
        blocks = [
            DialogueBlock(
                speaker="Locutor 1",
                start=0.0,
                end=6.0,
                timestamp_display="[00:00:00 - 00:00:06]",
                text="Turno 1",
            ),
            DialogueBlock(
                speaker="Locutor 2",
                start=6.0,
                end=10.0,
                timestamp_display="[00:00:06 - 00:00:10]",
                text="Turno 2",
            ),
        ]
        aligner = SpeechAligner()
        stats = aligner.calculate_speaker_stats(blocks)

        assert len(stats) == 2
        spk1 = next(s for s in stats if s.speaker == "Locutor 1")
        spk2 = next(s for s in stats if s.speaker == "Locutor 2")

        assert spk1.turn_count == 1
        assert spk1.total_speech_time == 6.0
        assert spk1.percentage_speech == 60.0

        assert spk2.turn_count == 1
        assert spk2.total_speech_time == 4.0
        assert spk2.percentage_speech == 40.0


class TestBuildTranscriptionResult:
    """Tests for build_transcription_result factory."""

    def test_build_transcription_result_complete(self):
        words = [
            WordTimestamp(word="Bom", original="Bom", start=0.0, end=0.5),
            WordTimestamp(word="dia", original="dia", start=0.6, end=1.0),
            WordTimestamp(word="Tudo", original="Tudo", start=1.5, end=2.0),
            WordTimestamp(word="bem?", original="bem?", start=2.1, end=2.8),
        ]
        segments = [
            DiarizationSegment(start=0.0, end=1.2, speaker="Locutor 1"),
            DiarizationSegment(start=1.4, end=3.0, speaker="Locutor 2"),
        ]
        metadata = TranscriptionMetadata(
            filename="audiencia.wav",
            duration_seconds=3.0,
            formatted_duration="00:00:03",
            language="pt",
            model_size="base",
            speakers_detected=0,
        )

        result = build_transcription_result(
            job_id="job-12345",
            metadata=metadata,
            words=words,
            speaker_segments=segments,
        )

        assert isinstance(result, TranscriptionResult)
        assert result.job_id == "job-12345"
        assert len(result.speakers) == 2
        assert len(result.dialogue) == 2
        assert len(result.words) == 4
        assert result.metadata.speakers_detected == 2
        assert "Bom dia Tudo bem?" in result.raw_text

    def test_build_transcription_result_empty_words(self):
        metadata = TranscriptionMetadata(
            filename="silence.wav",
            duration_seconds=5.0,
            formatted_duration="00:00:05",
            language="pt",
            model_size="base",
            speakers_detected=0,
        )
        result = build_transcription_result(
            job_id="job-silent",
            metadata=metadata,
            words=[],
            speaker_segments=[],
        )
        assert result.dialogue == []
        assert result.words == []
        assert result.speakers == []
        assert result.metadata.speakers_detected == 0
