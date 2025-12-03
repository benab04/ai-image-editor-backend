"""
API Router for Doodle Processing endpoints
S2 Image Pipeline with Qwen3VL API and Flux API
"""
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, Header, File, UploadFile, Form

from app.services.doodle_service import DoodleService
from app.models.doodle import DoodleResponse


router = APIRouter(
    prefix="/api/v1/doodle",
    tags=["Doodle"],
    responses={404: {"description": "Not found"}},
)


@router.post("", response_model=DoodleResponse)
async def process_doodle(
    doodle_image: UploadFile = File(..., description="Doodle/sketch image (black strokes on white background)"),
    sketched_image: UploadFile = File(..., description="Combined sketched image (original + sketch)"),
    image_context: Optional[str] = Form(None, description="Optional context about the original image"),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Process sketch through the S2 Image Pipeline using Qwen3VL API and Flux API.
    
    POST /api/v1/doodle
    
    This endpoint uses:
    - Qwen3VL 8B API for sketch intent extraction (sends both doodle_image and sketched_image)
    - Flux API for inpainting (uses sketched_image + generated inpainting command)
    
    Args:
        doodle_image: Doodle/sketch image file (multipart/form-data)
        sketched_image: Combined sketched image file (multipart/form-data)
        image_context: Optional context about the original image (form field)
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with base64 encoded result image and inpainting command
    """
    try:
        print("\n" + "="*50)
        print("🎨 Doodle Processing Request Received")
        print("="*50)
        
        # Validate file types
        if not doodle_image.content_type or not doodle_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="doodle_image must be an image file")
        
        if not sketched_image.content_type or not sketched_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="sketched_image must be an image file")
        
        # Read file contents
        doodle_file_bytes = await doodle_image.read()
        sketched_file_bytes = await sketched_image.read()
        
        if not doodle_file_bytes or len(doodle_file_bytes) == 0:
            raise HTTPException(status_code=400, detail="doodle_image file is empty")
        
        if not sketched_file_bytes or len(sketched_file_bytes) == 0:
            raise HTTPException(status_code=400, detail="sketched_image file is empty")
        
        # Process sketch through S2 pipeline
        # CHANGED: Added 'await' because the service method is now async
        result = await DoodleService.process_doodle(
            doodle_file_bytes,
            sketched_file_bytes,
            image_context
        )
        
        print(f"✅ Doodle Processing Complete! ({result['metadata']['processing_time']}s)")
        
        return result
        
    except HTTPException:
        raise
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")