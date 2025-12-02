"""
Pydantic models for Encryption and Session Management
"""
from pydantic import BaseModel, Field
from typing import Optional


class HandshakeRequest(BaseModel):
    """Request model for handshake/key exchange"""
    client_public_key: str = Field(..., description="Base64 encoded client public key")


class HandshakeResponse(BaseModel):
    """Response model for handshake"""
    server_public_key: str = Field(..., description="Base64 encoded server public key")
    session_id: str = Field(..., description="Session ID for tracking")


class EncryptedRequest(BaseModel):
    """Request model for encrypted data"""
    encrypted_data: str = Field(..., description="Base64 encoded encrypted data (includes auth tag)")
    nonce: str = Field(..., description="Base64 encoded nonce (12 bytes for ChaCha20-Poly1305)")


class EncryptedResponse(BaseModel):
    """Response model for encrypted data"""
    encrypted_data: str = Field(..., description="Base64 encoded encrypted response data")
    nonce: str = Field(..., description="Base64 encoded nonce")

