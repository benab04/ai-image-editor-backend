import logging
import time
import requests
from typing import Optional, Tuple
import urllib3

# Disable SSL warnings if we need to disable verification
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

# Import from config to allow environment variable override
from app.poster.pipeline.config import CUSTOM_MODEL_URL

# Default max_tokens - restored to 2048 to prevent 422 Client Error (context limit exceeded)
DEFAULT_MAX_TOKENS = 2048  # Reduced from 3072 to ensure prompt + completion fits in context window

# Prompt length limits (rough estimates: 1 token ≈ 4 characters)
SAFE_PROMPT_LENGTH_GEMINI = 8000  # ~2000 tokens - safe limit for Gemini
WARN_PROMPT_LENGTH_GEMINI = 6000  # ~1500 tokens - warn if exceeded
SAFE_PROMPT_LENGTH_QWEN = 6000  # ~1500 tokens - safe limit for Qwen VL
WARN_PROMPT_LENGTH_QWEN = 4000  # ~1000 tokens - warn if exceeded


def estimate_token_count(text: str) -> int:
    """Rough estimate of token count (1 token ≈ 4 characters)."""
    return len(text) // 4


def check_prompt_length(prompt: str, model: str = "gemini") -> Tuple[bool, int, int]:
    """
    Check if prompt length is within safe limits.
    
    Returns:
        (is_safe, char_count, estimated_tokens)
    """
    char_count = len(prompt)
    estimated_tokens = estimate_token_count(prompt)
    
    if model.lower() == "gemini":
        is_safe = char_count <= SAFE_PROMPT_LENGTH_GEMINI
        warn_threshold = WARN_PROMPT_LENGTH_GEMINI
    else:  # qwen
        is_safe = char_count <= SAFE_PROMPT_LENGTH_QWEN
        warn_threshold = WARN_PROMPT_LENGTH_QWEN
    
    if char_count > warn_threshold:
        logger.warning(f"Prompt length warning: {char_count} chars (~{estimated_tokens} tokens) exceeds recommended limit for {model}")
    
    return is_safe, char_count, estimated_tokens

# Retry configuration - reduced retries
MAX_RETRIES = 1  # Only retry for rate limits, not for SSL errors
INITIAL_BACKOFF = 5  # seconds
MAX_BACKOFF = 60  # seconds


def generate_with_gemini(template: str, image_base64: Optional[str] = None, timeout: int = 120) -> str:
    """
    Generate content with custom model API (Llama 3.2 3B - text only).
    
    Note: Function name kept for backward compatibility, but now uses custom model API.
    Note: image_base64 parameter is ignored - Llama 3.2 3B is text-only.
          Use generate_with_qwen_vl() for vision tasks.
    """
    last_error = None
    
    # Llama 3.2 3B is TEXT-ONLY - do NOT include image data
    # Image data would make the prompt too long and cause OOM errors
    if image_base64:
        logger.debug("image_base64 provided but Llama 3.2 3B is text-only - ignoring image data (this is expected)")
    
    prompt = template
    
    # Ensure endpoint URL has /generate
    api_url = CUSTOM_MODEL_URL.rstrip('/')
    if not api_url.endswith('/generate'):
        api_url = f"{api_url}/generate"
    
    logger.info(f"Using API URL: {api_url}")
    print(f"  🔗 API URL: {api_url}")
    
    for attempt in range(MAX_RETRIES + 1):  # +1 for initial attempt
        try:
            logger.info(f"Calling custom model API (attempt {attempt + 1}/{MAX_RETRIES + 1})...")
            print(f"  📡 Calling custom model API...")
            
            # Log prompt length stats for diagnostics
            char_count = len(prompt)
            estimated_tokens = estimate_token_count(prompt)
            logger.info(f"DEBUG: Prompt length: {char_count} chars, ~{estimated_tokens} tokens")
            
            if estimated_tokens > 2048:
                logger.warning(f"DEBUG: Prompt is very long (~{estimated_tokens} tokens). This might cause truncation or failure.")
            
            # Prepare request payload for Llama 3.2 3B API
            payload = {
                "prompt": prompt,
                "max_tokens": DEFAULT_MAX_TOKENS,
                "temperature": 0.7,
                "top_p": 0.9,
                "parse_json": True
            }
            
            # Make POST request - use verify=False immediately for SSL issues
            # SSL errors are connection issues, not worth retrying
            try:
                response = requests.post(
                    api_url,
                    json=payload,
                    timeout=timeout,
                    verify=False  # Disable SSL verification to avoid SSL errors
                )
            except requests.exceptions.SSLError as ssl_error:
                # If SSL error still occurs, don't retry - raise immediately
                logger.error(f"SSL error connecting to {api_url}: {ssl_error}")
                raise RuntimeError(f"SSL connection error: {ssl_error}") from ssl_error
            
            # Check for HTTP errors
            response.raise_for_status()
            
            # Debug: log raw response
            raw_text = response.text
            logger.info(f"Raw response (first 500 chars): {raw_text[:500]}")
            print(f"  📥 Raw response (first 200 chars): {raw_text[:200]}")
            
            # Parse response - try JSON first, then fallback to text
            try:
                response_data = response.json()
                logger.info(f"Parsed as JSON with keys: {list(response_data.keys()) if isinstance(response_data, dict) else 'not a dict'}")
            except ValueError as json_err:
                # If not JSON, treat as plain text
                logger.warning(f"Response is not JSON: {json_err}")
                response_data = raw_text
            
            # Extract text from response
            # Try common response formats
            if isinstance(response_data, dict):
                logger.info(f"Response dict keys: {list(response_data.keys())}")
                # Try different possible keys
                text = response_data.get("text") or response_data.get("response") or response_data.get("output") or response_data.get("content") or response_data.get("result") or response_data.get("generated_text")
                if text:
                    prompt_text = str(text).strip()
                else:
                    # If no standard key, try to get the first string value
                    if response_data:
                        first_key = list(response_data.keys())[0]
                        logger.info(f"Using first key: {first_key}")
                        text = str(response_data.get(first_key))
                        prompt_text = text.strip()
                    else:
                        prompt_text = ""
            elif isinstance(response_data, str):
                prompt_text = response_data.strip()
            else:
                # Fallback: convert to string
                prompt_text = str(response_data).strip()
            
            if not prompt_text:
                raise ValueError("Custom model API returned empty response")
            
            # Clean up markdown code blocks if present (handle nested markdown)
            import re
            # Remove markdown code blocks
            if "```json" in prompt_text:
                # Extract content between ```json and ```
                parts = prompt_text.split("```json", 1)
                if len(parts) > 1:
                    content = parts[1]
                    if "```" in content:
                        content = content.split("```")[0]
                    prompt_text = content.strip()
            elif "```" in prompt_text:
                # Generic code block
                parts = prompt_text.split("```", 2)
                if len(parts) >= 2:
                    prompt_text = parts[1].strip()
                    # Remove language identifier if present
                    if prompt_text.startswith("json"):
                        prompt_text = prompt_text[4:].strip()
            
            if not prompt_text:
                raise ValueError("Custom model API returned empty response after cleaning")
            
            # Check for garbage response (random characters, no readable text)
            # A valid response should have some normal text patterns
            readable_chars = len(re.findall(r'[a-zA-Z\s,.!?:;\'"{}()\[\]]', prompt_text))
            total_chars = len(prompt_text)
            
            logger.info(f"DEBUG: Response length: {total_chars} chars. Readable ratio: {readable_chars/total_chars if total_chars > 0 else 0:.2f}")
            
            if total_chars == 0:
                logger.error("DEBUG: Empty response received")
            elif total_chars > 0 and readable_chars / total_chars < 0.3:
                logger.warning(f"Response appears to be garbage (only {readable_chars}/{total_chars} readable chars)")
                print(f"  ⚠️ WARNING: API returned garbage/unreadable response!")
                print(f"     This is likely a server-side issue with the Llama model.")
                print(f"     Raw response: {prompt_text[:200]}")
                
                # Save bad response for debugging
                try:
                    with open("debug_bad_response.txt", "w", encoding="utf-8") as f:
                        f.write(f"Prompt length: {len(prompt)}\n\nPROMPT:\n{prompt[:500]}...\n\nRESPONSE:\n{prompt_text}")
                    logger.info("DEBUG: Saved bad response to debug_bad_response.txt")
                except:
                    pass
            
            logger.info(f"Custom model API response received (length: {len(prompt_text)})")
            print(f"  ✓ Custom model API response received: {prompt_text[:120]}...")
            return prompt_text
            
        except requests.exceptions.SSLError as ssl_error:
            # SSL errors - don't retry, raise immediately
            logger.error(f"SSL error: {ssl_error}")
            raise RuntimeError(f"SSL connection error: {ssl_error}") from ssl_error
            
        except requests.exceptions.HTTPError as e:
            last_error = e
            error_str = str(e)
            status_code = e.response.status_code if e.response else None
            
            # Only retry for rate limit errors (429)
            if status_code == 429:
                if attempt < MAX_RETRIES:
                    backoff = INITIAL_BACKOFF
                    logger.warning(f"Rate limited (429). Waiting {backoff}s before retry...")
                    print(f"  ⚠️ Rate limited. Waiting {backoff}s before retry...")
                    time.sleep(backoff)
                    continue
            
            # For other HTTP errors, raise immediately
            logger.error(f"Custom model API call failed: {e}")
            raise RuntimeError(f"Custom model API call failed: {e}") from e
            
        except Exception as e:
            last_error = e
            error_str = str(e)
            
            # Only retry for rate limit errors
            if "429" in error_str or "rate" in error_str.lower() or "quota" in error_str.lower():
                if attempt < MAX_RETRIES:
                    backoff = INITIAL_BACKOFF
                    logger.warning(f"Rate limited. Waiting {backoff}s before retry...")
                    print(f"  ⚠️ Rate limited. Waiting {backoff}s before retry...")
                    time.sleep(backoff)
                    continue
            
            # For other errors (including SSL), raise immediately
            logger.error(f"Custom model API call failed: {e}")
            raise RuntimeError(f"Custom model API call failed: {e}") from e
    
    # All retries exhausted (only for rate limits)
    logger.error(f"Custom model API call failed after {MAX_RETRIES + 1} attempts: {last_error}")
    raise RuntimeError(f"Custom model API call failed after {MAX_RETRIES + 1} attempts: {last_error}") from last_error
