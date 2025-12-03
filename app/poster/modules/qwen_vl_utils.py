import logging
import asyncio
import httpx  # CHANGED: Replaced requests with httpx
import json
import time
import urllib3

# Disable SSL warnings if we need to disable verification
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

from app.poster.pipeline.config import QWEN_VL_URL

# Configuration
DEFAULT_MAX_TOKENS = 2048
MAX_RETRIES = 1
INITIAL_BACKOFF = 5

# Prompt length limits for Qwen VL
SAFE_PROMPT_LENGTH_QWEN = 6000  # ~1500 tokens - safe limit
WARN_PROMPT_LENGTH_QWEN = 4000  # ~1000 tokens - warn if exceeded


def estimate_token_count(text: str) -> int:
    """Rough estimate of token count (1 token ≈ 4 characters)."""
    return len(text) // 4


# CHANGED: Added 'async'
async def generate_with_qwen_vl(prompt: str, image_base64: str, max_tokens: int = 2048, timeout: int = 180) -> str:
    """
    Generate content with Qwen VL API (vision-language model) - ASYNC.
    """
    if not image_base64:
        raise ValueError("image_base64 is required for Qwen VL API calls")
    
    last_error = None
    
    for attempt in range(MAX_RETRIES + 1):
        try:
            logger.info(f"Calling Qwen VL API (attempt {attempt + 1}/{MAX_RETRIES + 1})...")
            
            # Check prompt length and log warning if too long
            prompt_char_count = len(prompt)
            estimated_tokens = estimate_token_count(prompt)
            logger.info(f"Qwen VL prompt length: {prompt_char_count} chars (~{estimated_tokens} tokens)")
            
            # Log image size for debugging
            if image_base64:
                img_len = len(image_base64)
                logger.info(f"DEBUG: Image base64 length: {img_len} chars (~{img_len/1024/1024:.2f} MB)")
            
            if prompt_char_count > WARN_PROMPT_LENGTH_QWEN:
                logger.warning(f"Qwen VL prompt length ({prompt_char_count} chars) exceeds recommended limit ({WARN_PROMPT_LENGTH_QWEN} chars)")
                print(f"⚠️ Qwen VL prompt length warning: {prompt_char_count} chars (~{estimated_tokens} tokens)")
            
            if prompt_char_count > SAFE_PROMPT_LENGTH_QWEN:
                logger.error(f"Qwen VL prompt length ({prompt_char_count} chars) exceeds safe limit ({SAFE_PROMPT_LENGTH_QWEN} chars) - may cause truncation")
                print(f"❌ Qwen VL prompt too long: {prompt_char_count} chars - may cause issues")
            
            # Convert base64 to data URL format
            if not image_base64.startswith("data:"):
                data_url = f"data:image/jpeg;base64,{image_base64}"
            else:
                data_url = image_base64
            
            # New payload format with max_tokens and parse_json
            payload = {
                "prompt": prompt,
                "images": data_url,
                "max_tokens": max_tokens,
                "parse_json": True  # Let server handle JSON parsing
            }
            
            # CHANGED: Use httpx.AsyncClient with await
            # verify=False disables SSL verification
            async with httpx.AsyncClient(verify=False, timeout=float(timeout)) as client:
                try:
                    response = await client.post(QWEN_VL_URL, json=payload)
                except httpx.ConnectError as e:
                    logger.error(f"SSL/Connection error: {e}")
                    raise RuntimeError(f"SSL connection error: {e}") from e
            
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                last_error = e
                status_code = e.response.status_code
                try:
                    error_detail = e.response.json()
                    logger.error(f"HTTP {status_code} error detail: {error_detail}")
                except:
                    pass
                if status_code == 429 and attempt < MAX_RETRIES:
                    logger.warning(f"Rate limited. Waiting {INITIAL_BACKOFF}s...")
                    # CHANGED: asyncio.sleep
                    await asyncio.sleep(INITIAL_BACKOFF)
                    continue
                logger.error(f"Qwen VL API call failed: {e}")
                raise RuntimeError(f"Qwen VL API call failed: {e}") from e
            
            # Parse response
            try:
                response_data = response.json()
            except (ValueError, json.JSONDecodeError) as e:
                logger.error(f"Failed to parse API response: {e}")
                raise RuntimeError(f"Qwen VL API returned invalid JSON: {e}") from e
            
            # Extract content - new API returns {content, parsed, raw}
            content = response_data.get("content", "")
            parsed = response_data.get("parsed")  # Pre-parsed JSON if available
            
            # If we got pre-parsed JSON, return it as string for downstream processing
            if parsed:
                logger.info(f"✓ Qwen VL returned pre-parsed JSON")
                print(f"  ✓ Qwen VL response (parsed JSON): {str(parsed)[:150]}...")
                return json.dumps(parsed)
            
            # Otherwise return the cleaned content
            if content:
                logger.info(f"Qwen VL response received (length: {len(content)})")
                print(f"  ✓ Qwen VL response: {content[:150]}...")
                return content
            
            # Fallback to raw or response key
            raw = response_data.get("raw", response_data.get("response", ""))
            
            # Log raw response for debugging if parsing failed/empty
            logger.info(f"DEBUG: Qwen VL raw response keys: {list(response_data.keys())}")
            if raw:
                logger.info(f"DEBUG: Raw content preview: {str(raw)[:200]}...")
            
            if raw:
                logger.warning("Using raw/response fallback")
                return str(raw).strip()
            
            logger.error(f"DEBUG: Full response data: {response_data}")
            raise ValueError("Qwen VL API returned empty response")
                
        except Exception as e:
            last_error = e
            error_str = str(e)
            
            if ("429" in error_str or "rate" in error_str.lower()) and attempt < MAX_RETRIES:
                logger.warning(f"Rate limited. Waiting {INITIAL_BACKOFF}s...")
                # CHANGED: asyncio.sleep
                await asyncio.sleep(INITIAL_BACKOFF)
                continue
            
            logger.error(f"Qwen VL API call failed: {e}")
            raise RuntimeError(f"Qwen VL API call failed: {e}") from e
    
    logger.error(f"Qwen VL API failed after {MAX_RETRIES + 1} attempts: {last_error}")
    raise RuntimeError(f"Qwen VL API failed after {MAX_RETRIES + 1} attempts: {last_error}") from last_error


# CHANGED: Added 'async'
async def generate_with_qwen_vl_json(prompt: str, image_base64: str, max_tokens: int = 2048, timeout: int = 180) -> dict:
    """
    Generate content with Qwen VL API and return parsed JSON directly (ASYNC).
    Falls back to empty dict if parsing fails.
    """
    try:
        # CHANGED: Added 'await'
        response = await generate_with_qwen_vl(prompt, image_base64, max_tokens, timeout)
        
        # Try to parse as JSON
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            return json.loads(response)
            
    except Exception as e:
        logger.error(f"Failed to get JSON from Qwen VL: {e}")
        return {}