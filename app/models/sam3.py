"""
Pydantic models for SAM3 Segmentation feature
"""
from pydantic import BaseModel, Field
from typing import Optional, List


class SAM3SegmentRequest(BaseModel):
    """Request model for SAM3 point-based segmentation"""
    image_base64: str = Field(..., description="Base64 encoded image string")
    points: Optional[List[List[int]]] = Field(None, description="Optional list of points [[x1, y1], [x2, y2], ...]")


class SAM3SegmentBoxRequest(BaseModel):
    """Request model for SAM3 bounding box-based segmentation"""
    image_base64: str = Field(..., description="Base64 encoded image string")
    boxes: List[List[int]] = Field(..., description="List of bounding boxes in xyxy format [[x1, y1, x2, y2], ...]")
    box_labels: Optional[List[int]] = Field(None, description="Optional labels for each box (1=positive, 0=negative). Defaults to all positive.")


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

