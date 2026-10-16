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


def _clean_token(word_str: str) -> str:
    """Normalizes a word token for case-insensitive alphanumeric comparison."""
    return re.sub(r"[^\w]", "", word_str.lower(), flags=re.UNICODE)


def remove_phantom_word_timestamps(words: List[WordTimestamp]) -> List[WordTimestamp]:
    """
    Removes sequences of WordTimestamp tokens matching known Whisper phantom phrases
    (e.g. 'Obrigado por assistir', 'Legendas pela comunidade').
    """
    if not words:
        return []

    phantom_token_sequences = [
        ["obrigado", "por", "assistir"],
        ["obrigada", "por", "assistir"],
        ["legendas", "pela", "comunidade"],
        ["legenda", "pela", "comunidade"],
        ["inscrevase", "no", "canal"],
        ["inscreva", "se", "no", "canal"],
        ["deixe", "o", "seu", "like"],
        ["compartilhe", "este", "vídeo"],
        ["compartilhe", "este", "video"],
        ["thanks", "for", "watching"],
        ["thank", "you", "for", "watching"],
        ["subscribe", "to", "the", "channel"],
    ]

    cleaned_tokens = [_clean_token(w.word) for w in words]
    n_words = len(words)
    keep_mask = [True] * n_words

    for seq in phantom_token_sequences:
        seq_len = len(seq)
        if n_words < seq_len:
            continue
        for i in range(n_words - seq_len + 1):
            if cleaned_tokens[i : i + seq_len] == seq:
                for k in range(i, i + seq_len):
                    keep_mask[k] = False

    return [w for w, keep in zip(words, keep_mask) if keep]


def prune_word_timestamp_loops(
    words: List[WordTimestamp],
    max_repeats: int = 3,
) -> List[WordTimestamp]:
    """
    Detects and prunes consecutive n-gram repetition loops (n = 1..6 words)
    directly on the WordTimestamp stream.
    When an extreme decoder collapse loop is detected (count >= 6 consecutive repeats),
    collapses the hallucinated loop to a single occurrence.
    """
    if not words or len(words) <= max_repeats:
        return list(words)

    current_words = list(words)

    for n in range(1, 7):
        if len(current_words) <= max_repeats * n:
            continue

        i = 0
        new_words: List[WordTimestamp] = []
        modified = False
        norm_tokens = [_clean_token(w.word) for w in current_words]

        while i < len(current_words):
            if i + n <= len(current_words):
                ngram_norm = norm_tokens[i : i + n]
                if all(tok != "" for tok in ngram_norm):
                    count = 1
                    curr = i + n
                    while curr + n <= len(current_words):
                        if norm_tokens[curr : curr + n] == ngram_norm:
                            count += 1
                            curr += n
                        else:
                            break

                    if count > max_repeats:
                        modified = True
                        # Extreme decoder loop (>= 6 repeats, e.g. 80x 'ele contou' or 150x 'É.')
                        # collapses to 1 occurrence; mild repetition keeps max_repeats.
                        keep_count = 1 if count >= 6 else max_repeats
                        for r in range(keep_count):
                            new_words.extend(current_words[i + r * n : i + (r + 1) * n])
                        i = curr
                        continue

            new_words.append(current_words[i])
            i += 1

        if modified:
            current_words = new_words

    return current_words


def sanitize_words_and_text(
    words: List[WordTimestamp],
    raw_text: str,
) -> Tuple[List[WordTimestamp], str]:
    """
    Sanitizes both the list of WordTimestamp tokens and the raw_text string.
    Filters out phantom phrases and consecutive repeating n-gram loops (1 to 6 words)
    in both the word stream and raw text.
    """
    sanitized_text = sanitize_transcription_text(raw_text)

    if not words:
        return [], sanitized_text

    cleaned_words = remove_phantom_word_timestamps(words)
    cleaned_words = prune_word_timestamp_loops(cleaned_words, max_repeats=3)

    return cleaned_words, sanitized_text

