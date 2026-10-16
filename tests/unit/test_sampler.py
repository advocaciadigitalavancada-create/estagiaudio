"""
tests.unit.test_sampler
~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for the QA Spot-Check sampler module.
"""

import pytest
from estagiaudio.models import (
    DialogueBlock,
    TranscriptionMetadata,
    TranscriptionResult,
    WordTimestamp,
)
from estagiaudio.quality.sampler import extract_qa_samples


@pytest.fixture
def sample_result_multi_blocks():
    """Builds a realistic TranscriptionResult with multiple dialogue blocks and word confidences."""
    meta = TranscriptionMetadata(
        filename="audiencia.wav",
        duration_seconds=120.0,
        formatted_duration="00:02:00",
        language="pt",
        model_size="base",
        speakers_detected=2,
        transcribed_at="2026-10-02 10:00:00",
    )

    # Block 0: Início (high confidence)
    b0 = DialogueBlock(
        speaker="Locutor 1",
        start=1.0,
        end=5.0,
        timestamp_display="[00:00:01 - 00:00:05]",
        text="Declaro aberta a audiência de custódia.",
        words=[
            WordTimestamp(word="Declaro", original="Declaro", start=1.0, end=1.5, probability=0.98),
            WordTimestamp(word="aberta", original="aberta", start=1.5, end=2.0, probability=0.99),
            WordTimestamp(word="a", original="a", start=2.0, end=2.2, probability=0.99),
            WordTimestamp(word="audiência", original="audiência", start=2.2, end=3.0, probability=0.97),
        ],
    )

    # Block 1: Before midpoint (low confidence - point of attention)
    b1 = DialogueBlock(
        speaker="Locutor 2",
        start=30.0,
        end=35.0,
        timestamp_display="[00:00:30 - 00:00:35]",
        text="Voz abafada e inaudível no fundo.",
        words=[
            WordTimestamp(word="Voz", original="Voz", start=30.0, end=31.0, probability=0.45),
            WordTimestamp(word="abafada", original="abafada", start=31.0, end=32.5, probability=0.50),
            WordTimestamp(word="inaudível", original="inaudível", start=32.5, end=34.0, probability=0.40),
        ],
    )

    # Block 2: Near midpoint (~60s)
    b2 = DialogueBlock(
        speaker="Locutor 1",
        start=58.0,
        end=62.0,
        timestamp_display="[00:00:58 - 00:01:02]",
        text="Passamos agora à oitiva da testemunha.",
        words=[
            WordTimestamp(word="Passamos", original="Passamos", start=58.0, end=59.0, probability=0.95),
            WordTimestamp(word="agora", original="agora", start=59.0, end=60.0, probability=0.96),
        ],
    )

    # Block 3: Fim
    b3 = DialogueBlock(
        speaker="Locutor 1",
        start=115.0,
        end=119.0,
        timestamp_display="[00:01:15 - 00:01:19]",
        text="Nada mais havendo, encerro o ato.",
        words=[
            WordTimestamp(word="Nada", original="Nada", start=115.0, end=116.0, probability=0.99),
            WordTimestamp(word="encerro", original="encerro", start=116.0, end=117.0, probability=0.98),
        ],
    )

    return TranscriptionResult(
        job_id="test-job-qa-123",
        metadata=meta,
        dialogue=[b0, b1, b2, b3],
        raw_text="...",
    )


def test_extract_qa_samples_empty():
    meta = TranscriptionMetadata(
        filename="empty.wav",
        duration_seconds=0.0,
        formatted_duration="00:00:00",
        transcribed_at="2026-10-02 10:00:00",
    )
    result = TranscriptionResult(job_id="empty", metadata=meta, dialogue=[])
    samples = extract_qa_samples(result)
    assert samples == []


def test_extract_qa_samples_single_block():
    meta = TranscriptionMetadata(
        filename="short.wav",
        duration_seconds=5.0,
        formatted_duration="00:00:05",
        transcribed_at="2026-10-02 10:00:00",
    )
    b0 = DialogueBlock(
        speaker="Locutor 1",
        start=0.0,
        end=4.0,
        timestamp_display="[00:00:00 - 00:00:04]",
        text="Apenas uma frase curta.",
    )
    result = TranscriptionResult(job_id="single", metadata=meta, dialogue=[b0])
    samples = extract_qa_samples(result)
    assert len(samples) == 1
    assert samples[0].label == "Início"


def test_extract_qa_samples_multi_blocks_includes_inicio_meio_fim_and_attention(sample_result_multi_blocks):
    samples = extract_qa_samples(sample_result_multi_blocks)
    assert len(samples) == 4

    labels = [s.label for s in samples]
    assert "Início" in labels
    assert "Meio" in labels
    assert "Fim" in labels
    assert "Ponto de Atenção" in labels

    inicio = next(s for s in samples if s.label == "Início")
    assert "Declaro aberta" in inicio.text
    assert inicio.start == 1.0

    fim = next(s for s in samples if s.label == "Fim")
    assert "encerro o ato" in fim.text
    assert fim.end == 119.0

    atencao = next(s for s in samples if s.label == "Ponto de Atenção")
    assert "Voz abafada" in atencao.text
    assert atencao.avg_confidence < 0.60
