"""
API Router for Style Transfer endpoints
"""
import traceback
from typing import Optional


from fastapi import APIRouter, HTTPException, Header


from app.models.style_transfer import (
    StyleTransferByImageRequest,
    StyleTransferByTextRequest,
    StyleTransferResponse
)
from app.services.style_transfer_service import StyleTransferService


router = APIRouter(
    prefix="/api/v1/style-transfer",
    tags=["Style Transfer"],
    responses={404: {"description": "Not found"}},
)


# @router.post("/image", response_model=StyleTransferResponse)
# async def style_transfer_by_image(
#     request_body: StyleTransferByImageRequest,
#     x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
# ):
#     """
#     Style transfer using a reference image.
    
#     Args:
#         request_body: Contains source_image and target_image (base64 encoded)
#         x_session_id: Optional session ID (reserved for future use)
    
#     Returns:
#         JSON with base64 encoded result image
#     """
#     try:
#         print("\n" + "="*50)
#         print("🎨 Style Transfer by Image Request Received")
#         print("="*50)
        
#         # Process style transfer directly
#         result = StyleTransferService.transfer_by_image(
#             request_body.source_image,
#             request_body.target_image
#         )
        
#         print(f"✅ Style Transfer Complete! ({result['metadata']['processing_time']}s)")
        
#         return result
        
#     except Exception as e:
#         print(f"❌ Error: {str(e)}")
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=str(e))


@router.post("/text")
async def style_transfer_by_text(
    request_body: StyleTransferByTextRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Style transfer using a text prompt.
    
    Args:
        request_body: Contains source_image and prompt
        x_session_id: Optional session ID (reserved for future use)
    
    Returns:
        JSON with base64 encoded result image
    """
    try:
        print("\n" + "="*50)
        print("🎨 Style Transfer by Text Request Received")
        print("="*50)
        
        print(f"📝 Style prompt: {request_body.prompt}")
        
        # Process style transfer directly
        # CHANGED: Added 'await' because the service method is now async
        result = await StyleTransferService.transfer_by_text(
            request_body.source_image,
            request_body.prompt
        )
        
        print(f"✅ Style Transfer Complete! ({result['metadata']['processing_time']}s)")
        
        return result
        
    except ValueError as e:
        print(f"❌ Validation Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))