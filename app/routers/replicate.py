"""
API Router for Replicate endpoint
Forwards requests to QWEN_VL_API_URL/replicate
"""
import os
import traceback
import requests
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Body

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
    body: Dict[str, Any] = Body(...)
):
    """
    Forward request to QWEN_VL_API_URL/replicate and return the response.
    
    POST /api/v1/replicate
    
    This endpoint forwards the request body to QWEN_VL_API_URL/replicate
    and returns whatever response comes from that API.
    
    Args:
        body: Request body (will be forwarded as-is to QWEN_VL_API_URL/replicate)
    
    Returns:
        Response from QWEN_VL_API_URL/replicate (as-is)
    """
    try:
        if QWEN_VL_API_URL is None:
            raise HTTPException(
                status_code=500,
                detail="QWEN_VL_API_URL is not configured. Please set QWEN_VL_API_URL in your .env file."
            )
        
        # Construct the full URL
        api_url = f"{QWEN_VL_API_URL.rstrip('/')}/replicate"
        
        print(f"\n📡 Forwarding request to: {api_url}")
        print(f"   Request body keys: {list(body.keys()) if isinstance(body, dict) else 'N/A'}")
        
        # Forward the request to QWEN_VL_API_URL/replicate
        response = requests.post(
            api_url,
            json=body,
            headers={"Content-Type": "application/json"},
            timeout=300  # 5 minutes timeout
        )
        
        # Return the response as-is
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        else:
            # If not JSON, return as text
            return {"response": response.text, "status_code": response.status_code}
        
    except requests.exceptions.Timeout:
        print(f"❌ Request to {api_url} timed out")
        raise HTTPException(status_code=504, detail="Request to QWEN API timed out")
    except requests.exceptions.RequestException as e:
        print(f"❌ Request to {api_url} failed: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to connect to QWEN API: {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

