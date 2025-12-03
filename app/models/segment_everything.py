"""
Pydantic models for Segment Everything endpoint
"""
from pydantic import BaseModel, Field
from typing import List


class SegmentEverythingRequest(BaseModel):
    """Request model for segment everything"""
    image_base64: str = Field(..., description="Base64 encoded input image")


class LayerMask(BaseModel):
    """Individual layer and mask pair"""
    layer_image: str = Field(..., description="Base64 encoded RGBA layer (cropped, transparent background)")
    mask_image: str = Field(..., description="Base64 encoded mask (largest white region only)")


class SegmentEverythingResponse(BaseModel):
    """Response model for segment everything"""
    layers: List[LayerMask] = Field(..., description="List of extracted layers with their masks")
    total_layers: int = Field(..., description="Total number of layers extracted")
    message: str = "Segmentation complete"
