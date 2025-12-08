"""
API Router for Segment Everything endpoint
"""
import traceback
import base64
from typing import Optional

from fastapi import APIRouter, HTTPException, Header, UploadFile, File, Form

from app.models.segment_everything import SegmentEverythingResponse
from app.services.segment_everything_service import SegmentEverythingService


router = APIRouter(
    prefix="/api/v1/segment-everything",
    tags=["Segment Everything"],
    responses={404: {"description": "Not found"}},
)


@router.post("")
async def segment_everything(
    file: Optional[UploadFile] = File(None, description="Upload image file"),
    image_base64: Optional[str] = Form(None, description="Base64 string of image"),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Segment all objects in an image and return them as transparent layers.
    
    POST /api/v1/segment-everything
    
    Accepts either:
    1. Multipart file upload ('file')
    2. Base64 string ('image_base64')
    """
    try:
        print("\n" + "="*50)
        print("🎯 Segment Everything Request Received")
        print("="*50)
        print()
        image_bytes = None
        print("FIle",file,"IMage_Base64",image_base64)

        # 1. Handle File Upload
        if file:
            print("📂 Processing uploaded file...")
            image_bytes = await file.read()
        
        # 2. Handle Base64 String
        elif image_base64:
            print("🔤 Processing base64 string...")
            # Clean header if present (e.g., "data:image/png;base64,")
            if "," in image_base64:
                image_base64 = image_base64.split(",")[1]
            try:
                image_bytes = base64.b64decode(image_base64)
            except Exception:
                raise ValueError("Invalid Base64 string")
        
        # 3. Validation
        if not image_bytes:
            raise ValueError("No image provided. Send 'file' or 'image_base64'.")

        # Process using the Service (Passing bytes now)
        # CHANGED: Added 'await'
        result = await SegmentEverythingService.segment_everything(
            image_bytes=image_bytes,
            filename=file.filename if file else "uploaded_image.jpg",
            filetype=file.content_type if file else "image/jpeg"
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
    
