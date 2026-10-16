"""
estagiaudio.quality.sampler
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Extracts strategic spot-check QA samples (Início, Meio, Fim, and Menor Confiança)
from a TranscriptionResult to enable rapid human verification of audio and text coherence.
"""

from typing import List, Optional
from pydantic import BaseModel, Field
from estagiaudio.models import DialogueBlock, TranscriptionResult


class QASample(BaseModel):
    """
    Spot-check sample for rapid human validation.
    """
    label: str = Field(..., description="Sample label: 'Início', 'Meio', 'Fim', or 'Menor Confiança'")
    description: str = Field(..., description="Why this sample was selected")
    block_index: int = Field(..., description="Index of dialogue block in transcript")
    speaker: str = Field(..., description="Speaker identifier")
    start: float = Field(..., description="Start timestamp in seconds")
    end: float = Field(..., description="End timestamp in seconds")
    timestamp_display: str = Field(..., description="Formatted timestamp interval")
    text: str = Field(..., description="Transcribed spoken text")
    avg_confidence: float = Field(..., description="Average word confidence score (0.0 to 1.0)")


def _calculate_avg_confidence(block: DialogueBlock) -> float:
    """Calculates average word probability/confidence in a dialogue block."""
    if not block.words:
        return 1.0
    probs = [w.probability for w in block.words if getattr(w, "probability", None) is not None]
    if not probs:
        return 1.0
    return round(sum(probs) / len(probs), 3)


def extract_qa_samples(result: TranscriptionResult) -> List[QASample]:
    """
    Extracts 3 to 4 strategic QA samples from a TranscriptionResult:
    1. Início (First dialogue block)
    2. Meio (Dialogue block nearest to the temporal midpoint)
    3. Fim (Last dialogue block)
    4. Menor Confiança (Block with lowest average word confidence, if distinct)

    Returns empty list if no dialogue blocks exist.
    """
    dialogue = result.dialogue
    if not dialogue:
        return []

    n_blocks = len(dialogue)
    selected_indices = set()
    samples: List[QASample] = []

    # 1. Início (First block)
    first_idx = 0
    selected_indices.add(first_idx)
    first_block = dialogue[first_idx]
    samples.append(
        QASample(
            label="Início",
            description="Abertura da gravação",
            block_index=first_idx,
            speaker=first_block.speaker,
            start=first_block.start,
            end=first_block.end,
            timestamp_display=first_block.timestamp_display,
            text=first_block.text,
            avg_confidence=_calculate_avg_confidence(first_block),
        )
    )

    # If only 1 block, return early
    if n_blocks == 1:
        return samples

    # 2. Meio (Midpoint block by time or index)
    total_duration = result.metadata.duration_seconds
    mid_time = total_duration / 2.0 if total_duration > 0 else (dialogue[-1].end / 2.0)
    
    # Find block whose center is closest to mid_time
    mid_idx = min(
        range(n_blocks),
        key=lambda i: abs(((dialogue[i].start + dialogue[i].end) / 2.0) - mid_time)
    )

    if mid_idx not in selected_indices and mid_idx != n_blocks - 1:
        selected_indices.add(mid_idx)
        mid_block = dialogue[mid_idx]
        samples.append(
            QASample(
                label="Meio",
                description="Ponto central da gravação",
                block_index=mid_idx,
                speaker=mid_block.speaker,
                start=mid_block.start,
                end=mid_block.end,
                timestamp_display=mid_block.timestamp_display,
                text=mid_block.text,
                avg_confidence=_calculate_avg_confidence(mid_block),
            )
        )

    # 3. Fim (Last block)
    last_idx = n_blocks - 1
    if last_idx not in selected_indices:
        selected_indices.add(last_idx)
        last_block = dialogue[last_idx]
        samples.append(
            QASample(
                label="Fim",
                description="Encerramento da gravação",
                block_index=last_idx,
                speaker=last_block.speaker,
                start=last_block.start,
                end=last_block.end,
                timestamp_display=last_block.timestamp_display,
                text=last_block.text,
                avg_confidence=_calculate_avg_confidence(last_block),
            )
        )

    # 4. Risco / Menor Confiança (Block with lowest word confidence score)
    # Only if there are blocks with words attached
    blocks_with_conf = [
        (i, _calculate_avg_confidence(dialogue[i]))
        for i in range(n_blocks)
        if dialogue[i].words
    ]
    if blocks_with_conf:
        lowest_conf_idx, lowest_conf_score = min(blocks_with_conf, key=lambda x: x[1])
        # Include only if not already sampled and confidence is reasonably low (< 0.90)
        if lowest_conf_idx not in selected_indices and lowest_conf_score < 0.92:
            lowest_block = dialogue[lowest_conf_idx]
            samples.append(
                QASample(
                    label="Ponto de Atenção",
                    description=f"Menor confiança detectada ({int(lowest_conf_score * 100)}%)",
                    block_index=lowest_conf_idx,
                    speaker=lowest_block.speaker,
                    start=lowest_block.start,
                    end=lowest_block.end,
                    timestamp_display=lowest_block.timestamp_display,
                    text=lowest_block.text,
                    avg_confidence=lowest_conf_score,
                )
            )

    return samples
