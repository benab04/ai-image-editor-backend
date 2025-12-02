from pydantic import BaseModel, Field
from typing import List, Optional, Literal

class Metadata(BaseModel):
    face_detected: bool
    faces_count: int
    blur_level: Literal["none", "mild", "moderate", "strong"] = "none"
    color_state: str
    crowd_detected: bool

class SuggestionItem(BaseModel):
    rank: int
    issue: str
    description: str
    enhancement_prompt: str
    confidence: float

class AIAnalysisResponse(BaseModel):
    summary: str
    metadata: Metadata
    suggestions: List[SuggestionItem]
    guardrail_flag: bool
    manual_review: bool

# Standard wrapper for API response
class APIResponse(BaseModel):
    success: bool
    data: Optional[AIAnalysisResponse] = None
    error: Optional[str] = None

class ProcessResponse(BaseModel):
    success: bool
    rank_processed: int
    processed_image_base64: str
    final_prompt_used: str
    message: str

class APIProcessResponse(BaseModel):
    success: bool
    data: Optional[ProcessResponse] = None
    error: Optional[str] = None