"""
estagiaudio.web.schemas
~~~~~~~~~~~~~~~~~~~~~~~
Pydantic request models for Estagiaúdio Web REST endpoints.
"""

from typing import Optional

from pydantic import BaseModel, Field


class RenameSpeakerRequest(BaseModel):
    """Payload schema for renaming a speaker."""

    job_id: str = Field(..., description="Job identifier")
    old_name: str = Field(..., description="Current speaker name (e.g. 'Locutor 1')")
    new_name: str = Field(..., description="New speaker name (e.g. 'Carlos')")


class EditDialogueBlockRequest(BaseModel):
    """Payload schema for editing a specific dialogue block's text and/or speaker."""

    job_id: str = Field(..., description="Job identifier")
    block_index: int = Field(..., ge=0, description="Zero-based index of the dialogue block")
    new_text: Optional[str] = Field(None, description="Updated text for this dialogue block")
    new_speaker: Optional[str] = Field(None, description="Updated speaker name for this dialogue block")
