"""
Pydantic models for Edit endpoint
"""
from pydantic import BaseModel, Field
from typing import List


class EditRequest(BaseModel):
    """Request model for edit endpoint"""
    original_image: str = Field(..., description="Base64 encoded original image")
    mask_image: str = Field(..., description="Base64 encoded mask image")
    prompt: str = Field(..., description="Edit instruction prompt (e.g., 'make it red')")


class LayerMaskPair(BaseModel):
    """Individual layer and mask pair"""
    layer_image: str = Field(..., description="Base64 encoded RGBA layer")
    mask_image: str = Field(..., description="Base64 encoded mask")


class EditResponse(BaseModel):
    """Response model for edit endpoint"""
    edited_image: str = Field(..., description="Base64 encoded edited result image")
    new_layers: List[LayerMaskPair] = Field(..., description="Segmented layers from edited image")
    message: str = "Edit complete"
