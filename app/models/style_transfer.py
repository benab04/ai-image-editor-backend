"""
Pydantic models for Style Transfer feature
"""
from pydantic import BaseModel, Field
from typing import Optional


class StyleTransferByImageRequest(BaseModel):
    """Request model for image-to-image style transfer"""
    source_image: str = Field(..., description="Base64 encoded source image to be styled")
    target_image: str = Field(..., description="Base64 encoded reference image with desired style")


class StyleTransferByTextRequest(BaseModel):
    """Request model for text-to-style transfer"""
    source_image: str = Field(..., description="Base64 encoded source image to be styled")
    prompt: str = Field(..., description="Text description of the desired style")


class StyleTransferResponse(BaseModel):
    """Response model for style transfer"""
    success: bool
    result_image: str = Field(..., description="Base64 encoded result image")
    metadata: dict
    message: str
