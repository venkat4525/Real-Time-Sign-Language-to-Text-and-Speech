"""
Pydantic schemas for FastAPI sign language recognition service.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class LandmarkFrameRequest(BaseModel):
    """Single frame payload sent from client."""
    landmarks: List[float] = Field(..., description="Normalized 450-element landmark+velocity vector")
    crop_base64: Optional[str] = Field(None, description="Optional base64 encoded 224x224 RGB image crop")
    timestamp: Optional[float] = Field(None, description="Client timestamp in seconds")


class PredictionResponse(BaseModel):
    """Inference response returned to client."""
    window_ready: bool = Field(..., description="Whether 30-frame temporal buffer has accumulated")
    raw_gloss: Optional[str] = Field(None, description="Raw prediction of current window")
    raw_confidence: float = Field(0.0, description="Raw confidence score (0.0 to 1.0)")
    majority_gloss: Optional[str] = Field(None, description="Temporal majority vote winner")
    majority_confidence: float = Field(0.0, description="Average confidence of majority vote winner")
    vote_ratio: float = Field(0.0, description="Ratio of votes in buffer for the winning class")
    is_valid: bool = Field(False, description="True if confidence >= threshold and not idle")
    is_idle: bool = Field(True, description="True if signer is in resting state")
    new_gloss_added: Optional[str] = Field(None, description="Newly stabilized sign appended to sentence")
    accumulated_glosses: List[str] = Field(default_factory=list, description="Sequence of stable signs")
    formed_sentence: str = Field("", description="Grammatically translated natural English sentence")
    is_speaking: bool = Field(False, description="Whether speech synthesis is currently active")
    latency_ms: float = Field(0.0, description="Inference latency in milliseconds")


class SpeakRequest(BaseModel):
    """Request payload to trigger audio synthesis."""
    text: Optional[str] = Field(None, description="Text or sentence to vocalize (defaults to formed sentence)")
    lang: str = Field("en", description="Language code: 'en' (English), 'ta' (Tamil), 'hi' (Hindi)")


class VocabularyResponse(BaseModel):
    """Active sign language gloss vocabulary."""
    num_classes: int
    classes: List[str]
