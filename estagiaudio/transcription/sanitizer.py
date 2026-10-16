"""
estagiaudio.transcription.sanitizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Sanitizes transcription text and word timestamps to prevent / recover from
Whisper hallucination repetition loops, phantom credits, and excessive artifacts.
"""

import re
from typing import List, Tuple
from estagiaudio.models import WordTimestamp


# Known phantom hallucinations output by Whisper on silence/music in Portuguese & English
PHANTOM_PATTERNS = [
    r"(?i)\bobrigad[oa]\s+por\s+assistir\b",
    r"(?i)\blegendas?\s+pela\s+comunidade\b",
    r"(?i)\binscreva-?se\s+no\s+canal\b",
    r"(?i)\baté\s+a\s+próxima\b",
    r"(?i)\bdeixe\s+o\s+seu\s+like\b",
    r"(?i)\bcompartilhe\s+este\s+vídeo\b",
    r"(?i)\bthanks?\s+for\s+watching\b",
    r"(?i)\bsubscribe\s+to\s+the\s+channel\b",
]


def detect_and_prune_repetition(text: str, max_repeats: int = 3) -> str:
    """
    Detects and prunes repetitive hallucination loops (e.g., 'por que por que por que...').
    Works for 1 to 5 word n-grams repeated consecutively more than `max_repeats` times.
    """
    if not text or not text.strip():
        return ""

    words = text.split()
    if len(words) <= max_repeats:
        return text

    # Check n-grams of lengths 1 up to 5
    for n in range(1, 6):
        i = 0
        new_words: List[str] = []
        modified = False

        while i < len(words):
            if i + n <= len(words):
                ngram = words[i:i+n]
                ngram_lower = [w.lower() for w in ngram]
                
                # Count consecutive occurrences of this ngram
                count = 1
                curr = i + n
                while curr + n <= len(words):
                    next_ngram = [w.lower() for w in words[curr:curr+n]]
                    if next_ngram == ngram_lower:
                        count += 1
                        curr += n
                    else:
                        break

                if count > max_repeats:
                    # Prune to max_repeats occurrences
                    modified = True
                    for _ in range(max_repeats):
                        new_words.extend(ngram)
                    i = curr
                    continue

            new_words.append(words[i])
            i += 1

        if modified:
            words = new_words

    cleaned_text = " ".join(words)
    return cleaned_text


def remove_phantom_phrases(text: str) -> str:
    """Removes common Whisper phantom hallucination phrases."""
    cleaned = text
    for pat in PHANTOM_PATTERNS:
        cleaned = re.sub(pat, "", cleaned)
    # Normalize multiple whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def sanitize_transcription_text(text: str) -> str:
    """
    Main entry point to sanitize transcribed text.
    1. Removes phantom credit hallucinations.
    2. Prunes consecutive repetition loops.
    """
    if not text:
        return ""
    text = remove_phantom_phrases(text)
    text = detect_and_prune_repetition(text, max_repeats=3)
    return text.strip()


def sanitize_words_and_text(
    words: List[WordTimestamp],
    raw_text: str
) -> Tuple[List[WordTimestamp], str]:
    """
    Sanitizes both the list of WordTimestamp tokens and the raw_text string.
    Filters out consecutive repeating tokens in word list if loop occurred.
    """
    sanitized_text = sanitize_transcription_text(raw_text)
    
    if not words:
        return [], sanitized_text

    # Filter word tokens that repeat indefinitely
    cleaned_words: List[WordTimestamp] = []
    
    # 1-gram repetition guard on word stream
    repeat_count = 0
    last_word_clean = ""

    for w in words:
        w_clean = re.sub(r"[^\w]", "", w.word.lower())
        if not w_clean:
            cleaned_words.append(w)
            continue

        if w_clean == last_word_clean:
            repeat_count += 1
            if repeat_count <= 3:
                cleaned_words.append(w)
        else:
            repeat_count = 1
            last_word_clean = w_clean
            cleaned_words.append(w)

    return cleaned_words, sanitized_text
