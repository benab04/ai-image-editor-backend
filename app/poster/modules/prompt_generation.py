"""Prompt generation for Flux with background text support."""

import json
import logging
import re
from typing import Dict, Any

from app.poster.pipeline.state import PipelineState
from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.prompts.tier_system import CREATIVE_PROMPT_TEMPLATE, PRODUCT_PRESERVATION_RULES

logger = logging.getLogger(__name__)


# CHANGED: Added 'async'
async def generate_step1_prompt_node(state: PipelineState) -> Dict[str, Any]:
    """Generate creative prompt for Flux (ASYNC)."""
    logger.info("Generating creative prompt...")
    
    user_prompt = state.get("user_prompt", "")
    image_base64 = state.get("image_base64_input", "")
    
    if not user_prompt:
        raise ValueError("User prompt required")
    
    # Get params - extracted params have HIGHEST priority
    extracted = _get_params(state.get("extracted_params", ""))
    preferences = _get_params(state.get("user_preferences", ""))
    
    # Check for background text in user request
    background_text = _detect_background_text(user_prompt, extracted)
    if background_text:
        extracted["background_text"] = background_text
        logger.info(f"Background text detected: {background_text}")
        print(f"  📝 Background text will be included: {background_text}")
    
    # Log what we're applying
    if extracted:
        print(f"  🎯 User's explicit requirements (HIGHEST priority):")
        for k, v in extracted.items():
            print(f"     • {k}: {v}")
    
    # Generate creative prompt
    prompt = CREATIVE_PROMPT_TEMPLATE.format(
        original_prompt=user_prompt,
        user_requirements=json.dumps(extracted, indent=2) if extracted else "{}",
        mcq_preferences=json.dumps(preferences, indent=2) if preferences else "{}",
        preservation_rules=PRODUCT_PRESERVATION_RULES
    )
    
    # CHANGED: Added 'await'
    response = await generate_with_gemini(prompt, image_base64)
    creative_prompt = response.strip() if response else _fallback_prompt(user_prompt, extracted, preferences)
    
    # Ensure background text is in the creative prompt
    if background_text and background_text.lower() not in creative_prompt.lower():
        creative_prompt += f"\n\nIMPORTANT: Include visible text '{background_text}' in the background of the scene (on a wall, sign, neon display, or integrated into the environment)."
        logger.info(f"Appended background text instruction to creative prompt")
    
    logger.info(f"Creative prompt: {creative_prompt[:100]}...")
    return {"step1_template": creative_prompt}


def _detect_background_text(user_prompt: str, extracted: Dict[str, Any]) -> str:
    """Detect and extract background text from user request."""
    # Check if already extracted
    if extracted.get("background_text"):
        return extracted["background_text"]
    
    # Keywords that indicate background text request
    bg_text_patterns = [
        (r'text\s+(?:saying|reading|that\s+says|with)\s*["\']([^"\']+)["\']', 1),
        (r'["\']([^"\']+)["\']\s+(?:text|written|on\s+(?:wall|background|sign))', 1),
        (r'background\s+text\s*[:\-]?\s*["\']?([^"\']+)["\']?', 1),
        (r'write\s+["\']([^"\']+)["\']', 1),
        (r'(?:neon\s+sign|wall\s+text|sign)\s+(?:saying|with|reading)\s*["\']?([^"\']+)["\']?', 1),
        (r'text\s+["\']([^"\']+)["\']', 1),
    ]
    
    for pattern, group in bg_text_patterns:
        match = re.search(pattern, user_prompt, re.IGNORECASE)
        if match:
            return match.group(group).strip()
    
    # Check for explicit mentions without quotes
    prompt_lower = user_prompt.lower()
    if any(kw in prompt_lower for kw in ["background text", "text on wall", "neon sign", "wall text", "text in background", "text behind"]):
        # Try to find any quoted text
        quoted = re.findall(r'["\']([^"\']+)["\']', user_prompt)
        if quoted:
            return quoted[0]
    
    return ""


def _get_params(json_str: str) -> Dict[str, Any]:
    """Parse JSON string to dict."""
    if not json_str:
        return {}
    try:
        params = json.loads(json_str)
        return {k: v for k, v in params.items() if v and not k.startswith("_")}
    except:
        return {}


def _fallback_prompt(user_prompt: str, extracted: Dict, preferences: Dict) -> str:
    """Build fallback prompt."""
    parts = [user_prompt]
    
    # Extracted params first (highest priority)
    for k, v in extracted.items():
        if v:
            parts.append(f"{k}: {v}")
    
    # Then MCQ preferences
    for k, v in preferences.items():
        if v and k not in extracted:
            parts.append(f"{k}: {v}")
    
    parts.append("Professional product photography, high quality")
    
    return ". ".join(parts)


def get_all_user_choices(state: PipelineState) -> Dict[str, Any]:
    """Get all user choices for downstream nodes."""
    extracted = _get_params(state.get("extracted_params", ""))
    preferences = _get_params(state.get("user_preferences", ""))
    
    all_choices = []
    # Extracted params have HIGHEST priority
    for k, v in extracted.items():
        all_choices.append({"parameter": k, "value": str(v), "priority": "HIGHEST", "source": "user_request"})
    # MCQ choices have HIGH priority but don't override extracted
    for k, v in preferences.items():
        if k not in extracted:
            all_choices.append({"parameter": k, "value": str(v), "priority": "HIGH", "source": "mcq_choice"})
    
    return {
        "user_specified": extracted,
        "mcq_choices": preferences,
        "all_applied": all_choices
    }


def _get_product_details(state: PipelineState) -> Dict[str, Any]:
    """Get product details from state."""
    return state.get("_product_details", {})