"""
API Router for Drag and Drop (DND) / Object Relocation endpoints
"""
import traceback
import json
from typing import Optional, List


from fastapi import APIRouter, HTTPException, Header, UploadFile, File, Form
from pydantic import BaseModel, Field


# Import the Service containing the logic
from app.services.dnd_service import DNDService


router = APIRouter(
    prefix="/api/v1/dnd",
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


@router.post("/relocate")
async def relocate_object(
    file: UploadFile = File(..., description="Image file to process"),
    old_coordinates: str = Form(..., description="JSON string of [x, y] coordinates of object to move"),
    new_coordinates: str = Form(..., description="JSON string of [x, y] coordinates where to move object"),
    debug: bool = Form(False, description="Enable debug output"),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Relocate an object in an image from old coordinates to new coordinates.
    
    POST /api/v1/dnd/relocate
    
    Args:
        file: Image file to process
        old_coordinates: JSON string of [x, y] coordinates of object to move
        new_coordinates: JSON string of [x, y] coordinates where to move object
        debug: Optional debug flag
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with base64 encoded result image
    """
    try:
        # Read uploaded file contents
        file_contents = await file.read()
        
        # Parse JSON coordinates
        old_coords = json.loads(old_coordinates)
        new_coords = json.loads(new_coordinates)
        
        print("\n" + "="*50)
        print("🔄 DND Relocation Request Received")
        print("="*50)
        print(f"📍 Old coordinates: {old_coords}")
        print(f"📍 New coordinates: {new_coords}")
        
        # Process relocation using the Service (pass file bytes directly)
        # CHANGED: Added 'await' because the service method is now async
        result = await DNDService.relocate_object(
            image_bytes=file_contents,
            old_coordinates=old_coords,
            new_coordinates=new_coords,
            enable_debug=debug
        )
        
        processing_info = result.get('metadata', {}).get('processing_time', 'N/A')
        print(f"✅ DND Relocation Complete! (Time: {processing_info})")
        
        return result
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON Parse Error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid JSON in coordinates: {str(e)}")
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")