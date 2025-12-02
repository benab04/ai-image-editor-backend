"""
API Router for SAM3 Segmentation endpoints
"""
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from app.models.sam3 import (
    SAM3SegmentRequest,
    SAM3SegmentBoxRequest,
    SAM3SegmentResponse,
    SAM3SegmentBoxResponse
)
from app.services.sam3_service import SAM3Service

router = APIRouter(
    prefix="/api/v1/sam3",
    tags=["SAM3 Segmentation"],
    responses={404: {"description": "Not found"}},
)


@router.post("/segment", response_model=SAM3SegmentResponse)
async def segment_image(request: SAM3SegmentRequest):
    """
    Segment an image using SAM3 with point prompts.
    
    POST /api/v1/sam3/segment
    
    Args:
        image_base64: Base64 encoded image string
        points: Optional list of points [[x1, y1], [x2, y2], ...]
    
    Returns:
        JSON with masks and overlays as base64-encoded images
    """
    try:
        print("\n" + "="*50)
        print("🎯 SAM3 Point-Based Segmentation Request Received")
        print("="*50)
        
        # Validate inputs
        if not request.image_base64:
            raise HTTPException(status_code=400, detail="Missing image_base64")
        
        # Process segmentation
        result = SAM3Service.segment_with_points(
            request.image_base64,
            request.points
        )
        
        print("\n" + "="*50)
        print(f"✅ SAM3 Segmentation Complete! ({result['metadata']['processing_time']}s)")
        print("="*50 + "\n")
        
        return result
        
    except ValueError as e:
        print(f"\n❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/segment_box", response_model=SAM3SegmentBoxResponse)
async def segment_image_with_box(request: SAM3SegmentBoxRequest):
    """
    Segment an image using SAM3 with bounding box prompts.
    
    POST /api/v1/sam3/segment_box
    
    Args:
        image_base64: Base64 encoded image string
        boxes: List of bounding boxes in xyxy format [[x1, y1, x2, y2], ...]
        box_labels: Optional labels for each box (1=positive, 0=negative)
    
    Returns:
        JSON with masks and overlays as base64-encoded images
    """
    try:
        print("\n" + "="*50)
        print("📦 SAM3 Box-Based Segmentation Request Received")
        print("="*50)
        
        # Validate inputs
        if not request.image_base64:
            raise HTTPException(status_code=400, detail="Missing image_base64")
        
        if not request.boxes:
            raise HTTPException(status_code=400, detail="Missing boxes")
        
        # Validate boxes format
        for i, box in enumerate(request.boxes):
            if len(box) != 4:
                raise HTTPException(
                    status_code=400,
                    detail=f"Box {i} must have exactly 4 coordinates [x1, y1, x2, y2], got {len(box)}"
                )
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                raise HTTPException(
                    status_code=400,
                    detail=f"Box {i} has invalid coordinates. x2 must be > x1 and y2 must be > y1"
                )
        
        # Process segmentation
        result = SAM3Service.segment_with_boxes(
            request.image_base64,
            request.boxes,
            request.box_labels
        )
        
        print("\n" + "="*50)
        print(f"✅ SAM3 Box Segmentation Complete! ({result['metadata']['processing_time']}s)")
        print("="*50 + "\n")
        
        return result
        
    except ValueError as e:
        print(f"\n❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

