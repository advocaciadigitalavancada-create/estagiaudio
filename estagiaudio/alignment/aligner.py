"""
estagiaudio.alignment.aligner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Word-to-speaker alignment, turn consolidation, minutagem formatting,
and SpeakerStats computation.
Produces standardized DialogueBlock sequences and complete TranscriptionResult models.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union
from estagiaudio.alignment.minutagem import format_interval, format_seconds_to_hhmmss
from estagiaudio.diarization.cluster import DiarizationSegment
from estagiaudio.models import (
    DialogueBlock,
    SpeakerStats,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)


class SpeechAligner:
    """
    Aligns Whisper word tokens with diarization speaker intervals
    and consolidates them into dialogue blocks with [HH:MM:SS - HH:MM:SS] minutagem.
    """

    def __init__(
        self,
        pause_threshold: float = 2.0,
        max_words_per_block: int = 80,
    ):
        self.pause_threshold = float(pause_threshold)
        self.max_words_per_block = int(max_words_per_block)

    def align_words_to_speakers(
        self,
        words: List[WordTimestamp],
        speaker_segments: List[DiarizationSegment],
    ) -> List[Tuple[WordTimestamp, str]]:
        """
        Maps each word token to the speaker interval with maximum temporal overlap.
        If a word falls in an unassigned gap, assigns to the temporally nearest speaker.

        Args:
            words: List of WordTimestamp instances.
            speaker_segments: List of DiarizationSegment instances.

        Returns:
            List of (word, speaker_name) tuples.
        """
        if not words:
            return []

        if not speaker_segments:
            return [(w, "Locutor 1") for w in words]

        assigned: List[Tuple[WordTimestamp, str]] = []

        for w in words:
            best_speaker: Optional[str] = None
            max_overlap = 0.0

            # 1. Overlap calculation
            for seg in speaker_segments:
                overlap_start = max(w.start, seg.start)
                overlap_end = min(w.end, seg.end)
                overlap = max(0.0, overlap_end - overlap_start)
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = seg.speaker

            # 2. Nearest midpoint fallback if no overlap
            if best_speaker is None or max_overlap <= 0.0:
                w_mid = (w.start + w.end) / 2.0
                min_dist = float("inf")
                for seg in speaker_segments:
                    seg_mid = (seg.start + seg.end) / 2.0
                    dist = abs(w_mid - seg_mid)
                    if dist < min_dist:
                        min_dist = dist
                        best_speaker = seg.speaker

            if best_speaker is None:
                best_speaker = "Locutor 1"

            assigned.append((w, best_speaker))

        # 3. Speech turn inertia smoothing:
        # Short islands of 1 to 3 words surrounded by the same speaker without a pause
        # or sentence-ending punctuation are boundary overlap artifacts.
        n_assigned = len(assigned)
        if n_assigned >= 3:
            for island_len in (1, 2, 3):
                if n_assigned < island_len + 2:
                    continue
                i = 1
                while i <= n_assigned - island_len - 1:
                    prev_w, prev_spk = assigned[i - 1]
                    next_w, next_spk = assigned[i + island_len]
                    island_spks = [assigned[i + k][1] for k in range(island_len)]

                    if prev_spk == next_spk and any(s != prev_spk for s in island_spks):
                        first_island_w = assigned[i][0]
                        last_island_w = assigned[i + island_len - 1][0]
                        pause_before = max(0.0, first_island_w.start - prev_w.end)
                        pause_after = max(0.0, next_w.start - last_island_w.end)
                        prev_ends_sentence = prev_w.word.strip().endswith((".", "?", "!"))

                        max_pause = 0.40 if island_len == 1 else 0.30
                        if pause_before < max_pause and pause_after < max_pause and (island_len == 1 or not prev_ends_sentence):
                            for k in range(island_len):
                                assigned[i + k] = (assigned[i + k][0], prev_spk)
                            i += island_len
                            continue
                    i += 1

        return assigned

    def consolidate_dialogue_blocks(
        self,
        assigned_words: List[Tuple[WordTimestamp, str]],
    ) -> List[DialogueBlock]:
        """
        Aggregates consecutive same-speaker words into structured DialogueBlock turns.
        Splits blocks on speaker changes, pauses >= pause_threshold, or max_words_per_block.

        Args:
            assigned_words: List of (word, speaker) tuples.

        Returns:
            List of validated DialogueBlock instances.
        """
        if not assigned_words:
            return []

        blocks: List[DialogueBlock] = []
        current_words: List[WordTimestamp] = []
        current_speaker: str = assigned_words[0][1]
        current_start: float = assigned_words[0][0].start
        last_word_end: float = assigned_words[0][0].end

        def emit_current_block():
            nonlocal current_words, current_speaker, current_start, last_word_end
            if not current_words:
                return

            block_start = current_words[0].start
            block_end = max(block_start, current_words[-1].end)

            # Reconstruct text cleanly preserving hyphenated/numeric sub-tokens
            raw_tokens: List[str] = []
            for w in current_words:
                tok = (w.original if w.original else w.word).strip()
                if not tok:
                    continue
                if raw_tokens and (
                    tok.startswith("-")
                    or tok in {",", ".", ";", ":", "!", "?"}
                    or (len(tok) >= 2 and tok[0] in {".", ","} and tok[1].isdigit())
                ):
                    raw_tokens[-1] = raw_tokens[-1] + tok
                else:
                    raw_tokens.append(tok)

            text_str = " ".join(raw_tokens)
            from estagiaudio.transcription.legal_normalizer import normalize_legal_text
            text_str = normalize_legal_text(text_str)

            blocks.append(
                DialogueBlock(
                    speaker=current_speaker,
                    start=round(block_start, 3),
                    end=round(block_end, 3),
                    timestamp_display=format_interval(block_start, block_end),
                    text=text_str,
                    words=list(current_words),
                )
            )
            current_words = []

        for w, spk in assigned_words:
            speaker_changed = (spk != current_speaker)
            pause_occurred = bool(current_words and (w.start - last_word_end >= self.pause_threshold))
            max_words_reached = bool(len(current_words) >= self.max_words_per_block)

            if speaker_changed or pause_occurred or max_words_reached:
                emit_current_block()
                current_speaker = spk
                current_start = w.start

            current_words.append(w)
            last_word_end = w.end

        emit_current_block()
        return blocks

    def calculate_speaker_stats(
        self,
        dialogue_blocks: List[DialogueBlock],
    ) -> List[SpeakerStats]:
        """
        Computes turn count, speech duration, and percentage for each speaker.

        Args:
            dialogue_blocks: List of consolidated DialogueBlock instances.

        Returns:
            List of SpeakerStats instances.
        """
        if not dialogue_blocks:
            return []

        turn_counts: Dict[str, int] = defaultdict(int)
        speech_times: Dict[str, float] = defaultdict(float)

        for b in dialogue_blocks:
            turn_counts[b.speaker] += 1
            dur = max(0.0, b.end - b.start)
            speech_times[b.speaker] += dur

        total_speech = sum(speech_times.values())

        stats: List[SpeakerStats] = []
        for spk, turns in turn_counts.items():
            tot_time = speech_times[spk]
            if total_speech > 0.0:
                pct = round((tot_time / total_speech) * 100.0, 2)
            else:
                pct = 0.0

            stats.append(
                SpeakerStats(
                    speaker=spk,
                    turn_count=turns,
                    total_speech_time=round(tot_time, 3),
                    percentage_speech=pct,
                )
            )

        return stats

    def align(
        self,
        words: List[WordTimestamp],
        speaker_segments: List[DiarizationSegment],
    ) -> Tuple[List[DialogueBlock], List[SpeakerStats]]:
        """
        Convenience method performing full alignment and stats computation.

        Returns:
            Tuple of (dialogue_blocks, speaker_stats).
        """
        assigned = self.align_words_to_speakers(words, speaker_segments)
        dialogue = self.consolidate_dialogue_blocks(assigned)
        stats = self.calculate_speaker_stats(dialogue)
        return dialogue, stats


def build_transcription_result(
    job_id: str,
    metadata: TranscriptionMetadata,
    words: List[WordTimestamp],
    speaker_segments: List[DiarizationSegment],
    raw_text: Optional[str] = None,
    pause_threshold: float = 2.0,
) -> TranscriptionResult:
    """
    High-level factory function building a complete, validated TranscriptionResult.

    Args:
        job_id: Unique job identifier.
        metadata: Transcription run metadata.
        words: Flat list of all word timestamps.
        speaker_segments: Diarization speaker segments.
        raw_text: Optional plain text transcript.
        pause_threshold: Silence pause split threshold in seconds.

    Returns:
        Validated TranscriptionResult instance.
    """
    aligner = SpeechAligner(pause_threshold=pause_threshold)
    dialogue, stats = aligner.align(words, speaker_segments)

    if raw_text is None or not raw_text.strip():
        if dialogue:
            raw_text = " ".join(b.text for b in dialogue if b.text).strip()
        elif words:
            raw_text = " ".join(w.word for w in words if w.word).strip()
        else:
            raw_text = ""

    # Update metadata speaker count
    metadata.speakers_detected = max(1, len(stats)) if words else 0

    return TranscriptionResult(
        job_id=job_id,
        metadata=metadata,
        speakers=stats,
        dialogue=dialogue,
        words=words,
        raw_text=raw_text,
    )
