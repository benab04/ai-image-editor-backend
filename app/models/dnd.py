"""
Pydantic models for Drag and Drop (DND) / Object Relocation feature
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class RelocationRequest(BaseModel):
    """
    Request model for object relocation.
    Used for documentation and validation where applicable.
    """
    image_base64: str = Field(
        ..., 
        description="Base64 encoded image"
    )
    old_coordinates: List[int] = Field(
        ..., 
        description="[x, y] coordinates of a point on the object to move"
    )
    new_coordinates: List[int] = Field(
        ..., 
        description="[x, y] coordinates where to move the object"
    )
    debug: bool = Field(
        default=False, 
        description="Enable debug mode to save intermediate images"
    )


class RelocationResponse(BaseModel):
    """
    Response model for object relocation.
    """
    success: bool
    image_base64: str = Field(
        ..., 
        description="Base64 encoded result image"
    )
    message: str
    metadata: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Additional metadata about the processing (timing, debug paths, etc.)"
    )