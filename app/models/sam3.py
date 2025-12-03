"""
Pydantic models for SAM3 Segmentation feature
"""
from pydantic import BaseModel, Field
from typing import Optional, List


class SAM3Metadata(BaseModel):
    """Metadata returned from SAM3 segmentation"""
    num_masks: int = Field(..., description="Number of masks generated")
    mask_shape: List[int] = Field(..., description="Shape of the mask tensor")
    image_shape: List[int] = Field(..., description="Shape of the input image")
    processing_time: float = Field(..., description="Processing time in seconds")
    folder: Optional[str] = Field(None, description="Folder timestamp")


class SAM3SegmentResponse(BaseModel):
    """Response model for SAM3 point-based segmentation"""
    success: bool
    num_masks: int = Field(..., description="Number of masks generated")
    mask_shape: List[int] = Field(..., description="Shape of the mask tensor")
    image_shape: List[int] = Field(..., description="Shape of the input image")
    masks_base64: List[str] = Field(..., description="List of base64-encoded PNG mask images")
    overlays_base64: List[str] = Field(..., description="List of base64-encoded JPEG overlay images")
    metadata: SAM3Metadata
    message: str


class SAM3SegmentBoxResponse(BaseModel):
    """Response model for SAM3 bounding box-based segmentation"""
    success: bool
    num_masks: int = Field(..., description="Number of masks generated")
    mask_shape: List[int] = Field(..., description="Shape of the mask tensor")
    image_shape: List[int] = Field(..., description="Shape of the input image")
    input_boxes: List[List[int]] = Field(..., description="Input bounding boxes used")
    box_labels: List[int] = Field(..., description="Labels used for each box")
    masks_base64: List[str] = Field(..., description="List of base64-encoded PNG mask images")
    overlays_base64: List[str] = Field(..., description="List of base64-encoded JPEG overlay images")
    metadata: SAM3Metadata
    message: str