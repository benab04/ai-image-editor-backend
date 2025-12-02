"""
Pydantic models for Doodle Processing feature
"""
from pydantic import BaseModel, Field
from typing import Optional


class DoodleRequest(BaseModel):
    """Request model for doodle processing"""
    original_image: str = Field(..., description="Base64 encoded original image")
    doodle_image: str = Field(..., description="Base64 encoded doodle/sketch image")
    composite_image: str = Field(..., description="Base64 encoded composite (original + doodle)")


class DoodleMetadata(BaseModel):
    """Metadata returned from doodle processing"""
    context: str = Field(..., description="Context caption from original image")
    intent: str = Field(..., description="Intent interpreted from sketch")
    prompt: str = Field(..., description="Generated prompt for inpainting")
    processing_time: float = Field(..., description="Processing time in seconds")
    folder: str = Field(..., description="Folder timestamp")


class DoodleResponse(BaseModel):
    """Response model for doodle processing"""
    success: bool
    result_image: str = Field(..., description="Base64 encoded result image")
    metadata: DoodleMetadata
    message: str

