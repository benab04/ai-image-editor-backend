"""
API Router for Authentication and Encryption endpoints
"""
import json
import traceback
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Header, Request

from app.models.encryption import (
    HandshakeRequest,
    EncryptedRequest
)
from app.services.encryption_service import (
    EncryptionService,
    get_session_key,
    decrypt_request,
    encrypt_response
)

router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"],
    responses={404: {"description": "Not found"}},
)


@router.post("/handshake")
async def handshake(request: HandshakeRequest):
    """
    Perform key exchange with client.
    
    POST /api/v1/auth/handshake
    
    1. Receive client's public key
    2. Generate server's key pair
    3. Compute shared secret
    4. Derive session key
    5. Store session key (associated with client)
    6. Return server's public key
    """
    try:
        result = EncryptionService.perform_handshake(request.client_public_key)
        return result
        
    except Exception as e:
        print(f"❌ Handshake error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/secure-data")
async def secure_data(
    request: EncryptedRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Example endpoint that handles encrypted requests.
    
    POST /api/v1/auth/secure-data
    
    This demonstrates how to:
    1. Decrypt incoming encrypted data
    2. Process the request
    3. Encrypt the response
    """
    try:
        if not x_session_id:
            raise HTTPException(status_code=401, detail="Missing session ID")
        
        session_key = get_session_key(x_session_id)
        if not session_key:
            raise HTTPException(status_code=401, detail="Invalid session")
        
        # Decrypt the request
        decrypted = decrypt_request(
            request.encrypted_data,
            request.nonce,
            session_key
        )
        
        # Parse the decrypted JSON
        request_data = json.loads(decrypted)
        
        # Process your business logic here
        response_data = {
            'message': 'Data received successfully',
            'received': request_data,
            'timestamp': datetime.now().isoformat()
        }
        
        # Encrypt the response
        encrypted_response = encrypt_response(response_data, session_key)
        
        return encrypted_response
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Secure data error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
