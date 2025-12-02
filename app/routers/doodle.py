"""
API Router for Doodle Processing endpoints
"""
import traceback
from typing import Optional


from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel, Field


from app.services.doodle_service import DoodleService


router = APIRouter(
    prefix="/api/v1/doodle",
    tags=["Doodle"],
    responses={404: {"description": "Not found"}},
)


# Define Pydantic models for request/response
class DoodleRequest(BaseModel):
    original_image: str = Field(..., description="Base64 encoded original image")
    doodle_image: str = Field(..., description="Base64 encoded doodle/sketch image")
    composite_image: str = Field(..., description="Base64 encoded composite (original + doodle)")


class DoodleResponse(BaseModel):
    result_image: str
    metadata: dict


@router.post("", response_model=DoodleResponse)
async def process_doodle(
    request_body: DoodleRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Process doodle/sketch on an image using BLIP + Qwen + Flux inpainting.
    
    POST /api/v1/doodle
    
    Args:
        request_body: Contains original_image, doodle_image, and composite_image (all base64 encoded)
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with base64 encoded result image
    """
    try:
        print("\n" + "="*50)
        print("🎨 Doodle Processing Request Received")
        print("="*50)
        
        # Process doodle directly
        result = DoodleService.process_doodle(
            request_body.original_image,
            request_body.doodle_image,
            request_body.composite_image
        )
        
        print(f"✅ Doodle Processing Complete! ({result['metadata']['processing_time']}s)")
        
        return result
        
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
