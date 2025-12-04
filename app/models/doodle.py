"""
Pydantic models for Doodle Processing feature
S2 Image Pipeline with Qwen3VL API and Flux API
"""
from pydantic import BaseModel, Field


class DoodleResponse(BaseModel):
    """Response model for S2 pipeline sketch processing"""
    success: bool
    result_image: str = Field(..., description="Base64 encoded result image")
    inpainting_command: str = Field(...,
                                    description="Generated inpainting command from Qwen3VL")
    metadata: dict = Field(..., description="Processing metadata")
    message: str


# Alias for backward compatibility
S2DoodleResponse = DoodleResponse
