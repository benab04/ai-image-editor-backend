"""
API Router for Replicate endpoint
Forwards requests to QWEN_VL_API_URL/replicate
"""
import os
import traceback
import requests
from typing import Optional
from fastapi import APIRouter, HTTPException, File, UploadFile, Form

from dotenv import load_dotenv

load_dotenv()

# Load QWEN_VL_API_URL from .env
QWEN_VL_API_URL = os.getenv("QWEN_VL_API_URL")
if not QWEN_VL_API_URL:
    print("⚠️  WARNING: QWEN_VL_API_URL environment variable is not set.")
    print("   Please ensure QWEN_VL_API_URL is set in your .env file.")
    QWEN_VL_API_URL = None

router = APIRouter(
    prefix="/api/v1/replicate",
    tags=["Replicate"],
    responses={404: {"description": "Not found"}},
)


@router.post("")
async def replicate(
    user_prompt: str = Form(..., description="User prompt text"),
    reference_image: UploadFile = File(..., description="Reference image file"),
    original_image: UploadFile = File(..., description="Original image file")
):
    """
    Forward request to QWEN_VL_API_URL/replicate and return the response.
    
    POST /api/v1/replicate
    
    This endpoint accepts multipart/form-data and forwards it to QWEN_VL_API_URL/replicate.
    
    Args:
        user_prompt: User prompt text (form field)
        reference_image: Reference image file (multipart/form-data)
        original_image: Original image file (multipart/form-data)
    
    Returns:
        Response from QWEN_VL_API_URL/replicate (as-is)
    """
    # Construct the full URL early for error messages
    if QWEN_VL_API_URL is None:
        raise HTTPException(
            status_code=500,
            detail="QWEN_VL_API_URL is not configured. Please set QWEN_VL_API_URL in your .env file."
        )
    
    api_url = f"{QWEN_VL_API_URL.rstrip('/')}/replicate"
    
    try:
        # Validate file types
        if not reference_image.content_type or not reference_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="reference_image must be an image file")
        
        if not original_image.content_type or not original_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="original_image must be an image file")
        
        # Read file contents
        reference_image_bytes = await reference_image.read()
        original_image_bytes = await original_image.read()
        
        if not reference_image_bytes or len(reference_image_bytes) == 0:
            raise HTTPException(status_code=400, detail="reference_image file is empty")
        
        if not original_image_bytes or len(original_image_bytes) == 0:
            raise HTTPException(status_code=400, detail="original_image file is empty")
        
        print(f"\n📡 Forwarding request to: {api_url}")
        print(f"   user_prompt: {user_prompt[:100] if len(user_prompt) > 100 else user_prompt}...")
        print(f"   reference_image: {reference_image.filename} ({len(reference_image_bytes)} bytes)")
        print(f"   original_image: {original_image.filename} ({len(original_image_bytes)} bytes)")
        
        # Prepare multipart/form-data for forwarding
        files = [
            ('reference_image', (reference_image.filename or 'reference_image', reference_image_bytes, reference_image.content_type)),
            ('original_image', (original_image.filename or 'original_image', original_image_bytes, original_image.content_type))
        ]
        
        data = {
            'user_prompt': user_prompt
        }
        
        # Forward the request to QWEN_VL_API_URL/replicate
        response = requests.post(
            api_url,
            files=files,
            data=data,
            timeout=300  # 5 minutes timeout
        )
        
        # Return the response as-is
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        else:
            # If not JSON, return as text
            return {"response": response.text, "status_code": response.status_code}
        
    except HTTPException:
        raise
    except requests.exceptions.Timeout:
        print(f"❌ Request to {api_url} timed out")
        raise HTTPException(status_code=504, detail="Request to QWEN API timed out")
    except requests.exceptions.RequestException as e:
        print(f"❌ Request to {api_url} failed: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to connect to QWEN API: {str(e)}"
        )
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
