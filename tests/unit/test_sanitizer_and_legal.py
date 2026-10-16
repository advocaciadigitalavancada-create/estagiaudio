"""
tests.unit.test_sanitizer_and_legal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for loop sanitization, phantom hallucinations pruning,
legal rules normalizer, and SHA-256 calculation.
"""

from pathlib import Path
import pytest
from estagiaudio.models import WordTimestamp
from estagiaudio.transcription.sanitizer import (
    detect_and_prune_repetition,
    remove_phantom_phrases,
    sanitize_transcription_text,
    sanitize_words_and_text,
)
from estagiaudio.transcription.legal_normalizer import normalize_legal_text
from estagiaudio.audio.converter import compute_sha256


class TestSanitizer:
    """Tests for repetition loop detection and phantom phrase removal."""

    def test_prunes_exact_user_loop(self):
        # The exact loop from the user's screenshot
        text = "que por que por que por que por que por que por que por que por que por que por que por que por que por que por que"
        sanitized = detect_and_prune_repetition(text, max_repeats=3)
        assert sanitized.count("por que") <= 3

    def test_prunes_single_word_loop(self):
        text = "obrigado obrigado obrigado obrigado obrigado obrigado obrigado"
        sanitized = detect_and_prune_repetition(text, max_repeats=3)
        assert sanitized.split() == ["obrigado", "obrigado", "obrigado"]

    def test_removes_phantom_phrases(self):
        text = "Audiência encerrada. Obrigado por assistir. Legendas pela comunidade."
        cleaned = remove_phantom_phrases(text)
        assert "Obrigado por assistir" not in cleaned
        assert "Legendas pela comunidade" not in cleaned
        assert "Audiência encerrada." in cleaned

    def test_sanitize_words_and_text_stream(self):
        words = [
            WordTimestamp(word="por", original=" por", start=1.0, end=1.2),
            WordTimestamp(word="que", original=" que", start=1.2, end=1.4),
            WordTimestamp(word="por", original=" por", start=1.4, end=1.6),
            WordTimestamp(word="que", original=" que", start=1.6, end=1.8),
            WordTimestamp(word="por", original=" por", start=1.8, end=2.0),
            WordTimestamp(word="que", original=" que", start=2.0, end=2.2),
            WordTimestamp(word="por", original=" por", start=2.2, end=2.4),
            WordTimestamp(word="que", original=" que", start=2.4, end=2.6),
        ]
        raw_text = "por que por que por que por que"
        clean_words, clean_text = sanitize_words_and_text(words, raw_text)
        assert len(clean_words) == 6
        assert clean_text.count("por que") <= 3

    def test_massive_bigram_word_loop_collapses_to_single_occurrence(self):
        # Simulates Whisper 80x "ele contou" collapse loop
        words = []
        for i in range(20):
            words.append(WordTimestamp(word="ele", original=" ele", start=i * 0.4, end=i * 0.4 + 0.2))
            words.append(WordTimestamp(word="contou", original=" contou", start=i * 0.4 + 0.2, end=(i + 1) * 0.4))
        clean_words, _ = sanitize_words_and_text(words, "ele contou " * 20)
        assert [w.word for w in clean_words] == ["ele", "contou"]

    def test_removes_phantom_phrases_from_word_stream(self):
        words = [
            WordTimestamp(word="Audiência", original="Audiência", start=0.0, end=0.5),
            WordTimestamp(word="encerrada.", original="encerrada.", start=0.5, end=1.0),
            WordTimestamp(word="Obrigado", original="Obrigado", start=1.0, end=1.3),
            WordTimestamp(word="por", original="por", start=1.3, end=1.5),
            WordTimestamp(word="assistir.", original="assistir.", start=1.5, end=2.0),
        ]
        clean_words, _ = sanitize_words_and_text(words, "Audiência encerrada. Obrigado por assistir.")
        assert [w.word for w in clean_words] == ["Audiência", "encerrada."]


class TestLegalNormalizer:
    """Tests for deterministic legal terms normalization."""

    def test_normalizes_articles(self):
        text = "Conforme o artigo 33 e artigo 157 do código penal"
        normalized = normalize_legal_text(text)
        assert "art. 33" in normalized
        assert "art. 157" in normalized
        assert "CP" in normalized

    def test_normalizes_paragraphs_and_incisos(self):
        text = "artigo 405 parágrafo 2º inciso 1 do código de processo penal"
        normalized = normalize_legal_text(text)
        assert "art. 405" in normalized
        assert "§ 2º" in normalized
        assert "inc. I" in normalized
        assert "CPP" in normalized

    def test_normalizes_courts_and_systems(self):
        text = "Decisão do supremo tribunal federal e consulta ao sisbajud e renajud"
        normalized = normalize_legal_text(text)
        assert "STF" in normalized
        assert "SisbaJud" in normalized
        assert "Renajud" in normalized

    def test_normalizes_phonetic_errors_and_subtoken_spacing(self):
        text = (
            "Tentamos no CISBAJUDE e no bacém JUDE na sexta -feira, "
            "com proposta de anarária de 4 .000 reais e boletim no conselho do telar."
        )
        normalized = normalize_legal_text(text)
        assert "SisbaJud" in normalized
        assert "BacenJud" in normalized
        assert "sexta-feira" in normalized
        assert "proposta de honorários" in normalized
        assert "4.000" in normalized
        assert "Conselho Tutelar" in normalized


class TestSha256Checksum:
    """Tests for SHA-256 calculation."""

    def test_compute_sha256(self, tmp_path):
        dummy_file = tmp_path / "test.txt"
        dummy_file.write_bytes(b"Estagiaudio Forense 2026")
        hash_val = compute_sha256(dummy_file)
        assert len(hash_val) == 64
        assert isinstance(hash_val, str)

