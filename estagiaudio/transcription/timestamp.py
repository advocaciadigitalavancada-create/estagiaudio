"""
estagiaudio.transcription.timestamp
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Extraction, normalization, and validation of word-level timestamps.
Converts raw STT token alignments into validated WordTimestamp instances.
"""

import math
from typing import Any, Iterable, List, Optional, Union
from estagiaudio.models import WordTimestamp


def normalize_word_timestamp(
    word: str,
    original: Optional[str] = None,
    start: float = 0.0,
    end: float = 0.0,
    probability: float = 1.0,
) -> WordTimestamp:
    """
    Normalizes and constructs a validated WordTimestamp instance.

    Args:
        word: Cleaned or raw word token string.
        original: Original unstripped token (defaults to word if None).
        start: Start timestamp in seconds.
        end: End timestamp in seconds.
        probability: Confidence score (0.0 to 1.0).

    Returns:
        Validated WordTimestamp instance.
    """
    clean_word = str(word).strip()
    raw_original = str(original if original is not None else word)
    
    clean_start = round(max(0.0, float(start)), 3)
    clean_end = round(max(clean_start, float(end)), 3)
    clean_prob = round(max(0.0, min(1.0, float(probability))), 4)

    return WordTimestamp(
        word=clean_word if clean_word else raw_original.strip(),
        original=raw_original,
        start=clean_start,
        end=clean_end,
        probability=clean_prob,
    )


def extract_word_timestamps_from_segment(
    segment: Any,
    default_start: float = 0.0,
    default_end: float = 0.0,
) -> List[WordTimestamp]:
    """
    Extracts WordTimestamp instances from a faster-whisper Segment or dict object.
    If word timestamps are present on the segment, extracts and normalizes each word.
    If no word timestamps are attached, interpolates word intervals across segment duration.

    Args:
        segment: faster-whisper Segment, MockSegment, or dict.
        default_start: Fallback start time if segment.start is missing.
        default_end: Fallback end time if segment.end is missing.

    Returns:
        List of WordTimestamp instances.
    """
    seg_start = getattr(segment, "start", None)
    if seg_start is None and isinstance(segment, dict):
        seg_start = segment.get("start", default_start)
    if seg_start is None:
        seg_start = default_start
    seg_start = float(seg_start)

    seg_end = getattr(segment, "end", None)
    if seg_end is None and isinstance(segment, dict):
        seg_end = segment.get("end", default_end)
    if seg_end is None:
        seg_end = default_end
    seg_end = float(seg_end)

    words_attr = getattr(segment, "words", None)
    if words_attr is None and isinstance(segment, dict):
        words_attr = segment.get("words", None)

    extracted: List[WordTimestamp] = []

    if words_attr:
        last_end = seg_start
        for w in words_attr:
            w_text = getattr(w, "word", None)
            if w_text is None and isinstance(w, dict):
                w_text = w.get("word", "")
            if w_text is None:
                w_text = ""

            w_orig = getattr(w, "original", None)
            if w_orig is None and isinstance(w, dict):
                w_orig = w.get("original", str(w_text))
            if w_orig is None:
                w_orig = str(w_text)

            w_start = getattr(w, "start", None)
            if w_start is None and isinstance(w, dict):
                w_start = w.get("start", last_end)
            if w_start is None:
                w_start = last_end
            w_start = float(w_start)

            w_end = getattr(w, "end", None)
            if w_end is None and isinstance(w, dict):
                w_end = w.get("end", w_start)
            if w_end is None:
                w_end = w_start
            w_end = float(w_end)

            w_prob = getattr(w, "probability", None)
            if w_prob is None and isinstance(w, dict):
                w_prob = w.get("probability", 1.0)
            if w_prob is None:
                w_prob = 1.0
            w_prob = float(w_prob)

            # Monotonicity guard
            if w_start < last_end:
                w_start = last_end
            if w_end < w_start:
                w_end = w_start

            item = normalize_word_timestamp(
                word=str(w_text),
                original=str(w_orig),
                start=w_start,
                end=w_end,
                probability=w_prob,
            )
            extracted.append(item)
            last_end = item.end
    else:
        # Interpolate words from segment text
        text = getattr(segment, "text", "")
        if not text and isinstance(segment, dict):
            text = segment.get("text", "")
        tokens = str(text).split()
        if tokens:
            seg_dur = max(0.01, seg_end - seg_start)
            token_dur = seg_dur / len(tokens)
            for idx, token in enumerate(tokens):
                t_start = seg_start + (idx * token_dur)
                t_end = t_start + token_dur
                extracted.append(
                    normalize_word_timestamp(
                        word=token.strip(),
                        original=token,
                        start=t_start,
                        end=t_end,
                        probability=1.0,
                    )
                )

    return extracted


def extract_all_word_timestamps(
    segments: Iterable[Any]
) -> List[WordTimestamp]:
    """
    Extracts and concatenates all word timestamps from a sequence of segments.
    Ensures strict global temporal monotonicity.

    Args:
        segments: Iterable of faster-whisper Segments or dicts.

    Returns:
        List of monotonic WordTimestamp instances.
    """
    all_words: List[WordTimestamp] = []
    last_end = 0.0

    for seg in segments:
        seg_words = extract_word_timestamps_from_segment(seg)
        for w in seg_words:
            # Enforce global monotonicity
            start = max(last_end, w.start)
            end = max(start, w.end)
            if start != w.start or end != w.end:
                w = normalize_word_timestamp(
                    word=w.word,
                    original=w.original,
                    start=start,
                    end=end,
                    probability=w.probability,
                )
            all_words.append(w)
            last_end = w.end

    return all_words
