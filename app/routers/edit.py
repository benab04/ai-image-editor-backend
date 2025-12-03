"""
API Router for Edit endpoint
"""
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, Header

from app.models.edit import (
    EditRequest,
    EditResponse
)
from app.services.edit_service import EditService


router = APIRouter(
    prefix="/api/v1/edit",
    tags=["Edit"],
    responses={404: {"description": "Not found"}},
)


@router.post("/", response_model=EditResponse)
async def edit_image(
    request_body: EditRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Edit an image using AI and return segmented layers.
    
    POST /api/v1/edit/
    
    Flow:
    1. Uses Flux to edit the image based on prompt and mask
    2. Segments all objects in the edited image
    3. Returns both the edited image and extracted layers
    
    Args:
        request_body: Contains original_image, mask_image, and prompt
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with edited_image and new_layers array
    """
    try:
        print("\n" + "="*50)
        print("🎨 Edit Request Received")
        print("="*50)
        print(f"📝 Prompt: {request_body.prompt}")
        
        # Process using the Service
        # CHANGED: Added 'await'
        result = await EditService.edit_and_segment(
            original_image=request_body.original_image,
            mask_image=request_body.mask_image,
            prompt=request_body.prompt
        )
        
        print(f"✅ Edit Complete! {len(result['new_layers'])} new layers extracted.")
        
        return result
        
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")