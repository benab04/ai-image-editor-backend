"""
API Router for Drag and Drop (DND) / Object Relocation endpoints
"""
import traceback
from typing import Optional, List


from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel, Field


# Import the Service containing the logic
from app.services.dnd_service import DNDService


router = APIRouter(
    prefix="/api/dnd",
    tags=["Drag and Drop"],
    responses={404: {"description": "Not found"}},
)


# Define Pydantic models for request/response
class DNDRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image")
    old_coordinates: List[int] = Field(..., description="[x, y] coordinates of object to move")
    new_coordinates: List[int] = Field(..., description="[x, y] coordinates where to move object")
    debug: bool = Field(False, description="Enable debug output")


class DNDResponse(BaseModel):
    result_image: str
    metadata: dict


@router.post("/relocate", response_model=DNDResponse)
async def relocate_object(
    request_body: DNDRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Relocate an object in an image from old coordinates to new coordinates.
    
    POST /api/dnd/relocate
    
    Args:
        request_body: Contains image_base64, old_coordinates, new_coordinates, and optional debug flag
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with base64 encoded result image
    """
    try:
        print("\n" + "="*50)
        print("🔄 DND Relocation Request Received")
        print("="*50)
        print(f"📍 Old coordinates: {request_body.old_coordinates}")
        print(f"📍 New coordinates: {request_body.new_coordinates}")
        
        # Process relocation using the Service
        result = DNDService.relocate_object(
            image_base64=request_body.image_base64,
            old_coordinates=request_body.old_coordinates,
            new_coordinates=request_body.new_coordinates,
            enable_debug=request_body.debug
        )
        
        processing_info = result.get('metadata', {}).get('processing_time', 'N/A')
        print(f"✅ DND Relocation Complete! (Time: {processing_info})")
        
        return result
        
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
