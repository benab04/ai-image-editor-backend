"""
API Router for SAM3 Segmentation endpoints
"""
import traceback
import json
import base64
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, UploadFile, File, Form

from app.models.sam3 import (
    SAM3SegmentResponse,
    SAM3SegmentBoxResponse
)
from app.services.sam3_service import SAM3Service

router = APIRouter(
    prefix="/api/v1/sam3",
    tags=["SAM3 Segmentation"],
    responses={404: {"description": "Not found"}},
)


@router.post("/segment")
async def segment_image(
    file: UploadFile = File(...),
    points: Optional[str] = Form(None)
):
    """
    Segment an image using SAM3 with point prompts via FormData.
    """
    try:
        print("\n" + "="*50)
        print("🎯 SAM3 Point-Based Segmentation Request Received")
        print("="*50)
        
        # 1. Read the image file bytes
        file_content = await file.read()
        if not file_content:
             raise HTTPException(status_code=400, detail="Empty file uploaded")

        # 2. Parse the stringified points back into a list (if provided)
        points_list = None
        if points:
            try:
                points_list = json.loads(points)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON format for points")

        # 3. Process segmentation
        # CHANGED: Added 'await'
        result = await SAM3Service.segment_with_points(
            image_bytes=file_content,
            points=points_list
        )
        
        print("\n" + "="*50)
        # print(f"✅ SAM3 Segmentation Complete!")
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
async def segment_image_with_box(
    file: UploadFile = File(...),
    boxes: str = Form(...),
    box_labels: Optional[str] = Form(None)
):
    """
    Segment an image using SAM3 with bounding box prompts via FormData.
    """
    try:
        print("\n" + "="*50)
        print("📦 SAM3 Box-Based Segmentation Request Received")
        print("="*50)
        
        # 1. Read file
        file_content = await file.read()
        if not file_content:
            raise HTTPException(status_code=400, detail="Missing image file")

        # 2. Parse boxes JSON
        try:
            boxes_list = json.loads(boxes)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON format for boxes")
            
        if not boxes_list:
            raise HTTPException(status_code=400, detail="Missing boxes")

        # 3. Parse box_labels JSON
        box_labels_list = None
        if box_labels:
            try:
                box_labels_list = json.loads(box_labels)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON format for box_labels")

        # 4. Validate boxes format
        for i, box in enumerate(boxes_list):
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
        
        # 5. Process segmentation
        # CHANGED: Added 'await'
        result = await SAM3Service.segment_with_boxes(
            image_bytes=file_content,
            boxes=boxes_list,
            box_labels=box_labels_list
        )
        
        print("\n" + "="*50)
        # print(f"✅ SAM3 Box Segmentation Complete!")
        print("="*50 + "\n")
        
        return result
        
    except ValueError as e:
        print(f"\n❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")