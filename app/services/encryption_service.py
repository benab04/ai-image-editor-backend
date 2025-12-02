"""
Service layer for encryption and session management
"""
import os
import base64
import hashlib
import json
from typing import Optional, Dict, Any
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305


# In-memory session storage (use Redis/database in production)
_sessions: Dict[str, Dict] = {}


def get_session_key(session_id: str) -> Optional[bytes]:
    """
    Retrieve session key for a given session ID
    
    Args:
        session_id: The session identifier
        
    Returns:
        32-byte session key or None if session doesn't exist
    """
    if session_id not in _sessions:
        return None
    return _sessions[session_id]['session_key']


def create_session(client_public_key: bytes) -> tuple[str, bytes]:
    """
    Create a new session with key exchange
    
    Args:
        client_public_key: Client's public key bytes
        
    Returns:
        Tuple of (session_id, server_secret)
    """
    # Generate server's 32-byte secret
    server_secret = os.urandom(32)
    
    # Combine client and server keys to create shared material
    shared_material = client_public_key + server_secret
    
    # Derive session key using SHA-256
    shared_hex = shared_material.hex()
    session_key = hashlib.sha256(shared_hex.encode()).digest()
    
    # Generate session ID from client's public key
    session_id = hashlib.sha256(client_public_key).hexdigest()[:16]
    
    # Store the session
    _sessions[session_id] = {
        'session_key': session_key,
        'client_public_key': client_public_key
    }
    
    return session_id, server_secret


def decrypt_request(encrypted_data: str, nonce: str, session_key: bytes) -> str:
    """
    Decrypt incoming request data using ChaCha20-Poly1305.
    Must match the encryption in services/EncryptionService.ts
    
    Args:
        encrypted_data: Base64 encoded ciphertext (includes auth tag)
        nonce: Base64 encoded nonce (12 bytes)
        session_key: 32-byte session key
    
    Returns:
        Decrypted plaintext string
        
    Raises:
        ValueError: If decryption fails or parameters are invalid
    """
    # Decode from base64
    ciphertext_with_tag = base64.b64decode(encrypted_data)
    nonce_bytes = base64.b64decode(nonce)
    
    # Verify nonce length
    if len(nonce_bytes) != 12:
        raise ValueError(f'Invalid nonce length: {len(nonce_bytes)} (expected 12)')
    
    # Verify key length
    if len(session_key) != 32:
        raise ValueError(f'Invalid session key length: {len(session_key)} (expected 32)')
    
    # Decrypt using ChaCha20-Poly1305
    cipher = ChaCha20Poly1305(session_key)
    
    try:
        plaintext_bytes = cipher.decrypt(nonce_bytes, ciphertext_with_tag, None)
        return plaintext_bytes.decode('utf-8')
    except Exception as e:
        raise ValueError(f'Decryption failed: {str(e)}')


def encrypt_response(data: Any, session_key: bytes) -> dict:
    """
    Encrypt outgoing response data using ChaCha20-Poly1305.
    Must match the decryption in services/EncryptionService.ts
    
    Args:
        data: Data to encrypt (dict or string)
        session_key: 32-byte session key
    
    Returns:
        Dict with encrypted_data and nonce (both base64 encoded)
    """
    # Generate random 12-byte nonce
    nonce = os.urandom(12)
    
    # Convert data to bytes
    if isinstance(data, dict):
        data = json.dumps(data)
    plaintext_bytes = data.encode('utf-8')
    
    # Encrypt using ChaCha20-Poly1305
    cipher = ChaCha20Poly1305(session_key)
    ciphertext_with_tag = cipher.encrypt(nonce, plaintext_bytes, None)
    
    return {
        'encrypted_data': base64.b64encode(ciphertext_with_tag).decode('utf-8'),
        'nonce': base64.b64encode(nonce).decode('utf-8')
    }


def decrypt_and_parse_request(body: dict, session_id: Optional[str]) -> tuple[dict, bool, Optional[bytes]]:
    """
    Helper to decrypt request if encrypted, or return as-is if not.
    
    Args:
        body: Request body (may be encrypted or plain)
        session_id: Session ID from header (may be None)
        
    Returns:
        Tuple of (parsed_data, is_encrypted, session_key)
        
    Raises:
        ValueError: If encrypted request but missing/invalid session
    """
    is_encrypted = 'encrypted_data' in body and 'nonce' in body
    
    if is_encrypted:
        if not session_id:
            raise ValueError("Missing X-Session-ID for encrypted request")
        
        session_key = get_session_key(session_id)
        if not session_key:
            raise ValueError("Invalid session")
        
        # Decrypt the request
        decrypted = decrypt_request(
            body['encrypted_data'],
            body['nonce'],
            session_key
        )
        return json.loads(decrypted), True, session_key
    else:
        return body, False, None


class EncryptionService:
    """Service class for encryption operations"""
    
    @staticmethod
    def perform_handshake(client_public_key_b64: str) -> dict:
        """
        Perform key exchange with client.
        
        Args:
            client_public_key_b64: Base64 encoded client public key
            
        Returns:
            Dict with server_public_key and session_id
        """
        # Decode client's public key
        client_public_key = base64.b64decode(client_public_key_b64)
        
        # Create session
        session_id, server_secret = create_session(client_public_key)
        
        print(f"🔐 Handshake completed for session: {session_id}")
        
        return {
            'server_public_key': base64.b64encode(server_secret).decode('utf-8'),
            'session_id': session_id
        }
    
    @staticmethod
    def encrypt_if_needed(data: dict, is_encrypted: bool, session_key: Optional[bytes]) -> dict:
        """
        Encrypt response if the request was encrypted.
        
        Args:
            data: Response data to potentially encrypt
            is_encrypted: Whether the original request was encrypted
            session_key: Session key for encryption (if needed)
            
        Returns:
            Original data or encrypted response
        """
        if is_encrypted and session_key:
            return encrypt_response(data, session_key)
        return data

