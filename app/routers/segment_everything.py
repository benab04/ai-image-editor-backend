"""
API Router for Segment Everything endpoint
"""
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, Header

from app.models.segment_everything import (
    SegmentEverythingRequest,
    SegmentEverythingResponse
)
from app.services.segment_everything_service import SegmentEverythingService


router = APIRouter(
    prefix="/api/v1/segment-everything",
    tags=["Segment Everything"],
    responses={404: {"description": "Not found"}},
)


@router.post("/", response_model=SegmentEverythingResponse)
async def segment_everything(
    request_body: SegmentEverythingRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Segment all objects in an image and return them as transparent layers.
    
    POST /api/v1/segment-everything/
    
    Args:
        request_body: Contains image_base64
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with list of layers (each with layer_image and mask_image)
    """
    try:
        print("\n" + "="*50)
        print("🎯 Segment Everything Request Received")
        print("="*50)
        
        # Process using the Service
        # CHANGED: Added 'await'
        result = await SegmentEverythingService.segment_everything(
            image_base64=request_body.image_base64
        )
        
        print(f"✅ Segmentation Complete! {result['total_layers']} layers extracted.")
        
        return result
        
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")