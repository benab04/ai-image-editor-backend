"""Gemini Nodes - Generate JSON for Flux with background text support."""

import logging
import json
import re
from typing import Dict, Any

from app.poster.pipeline.state import PipelineState
from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.prompts.tier_system import FLUX_JSON_PROMPT, PRODUCT_PRESERVATION_RULES

logger = logging.getLogger(__name__)


def parse_json_from_response(response_text: str) -> Dict[str, Any]:
    """Parse JSON from response with error fixing."""
    if not response_text:
        return _get_fallback_json()
    
    response_text = response_text.strip()
    
    # Remove markdown
    if "```json" in response_text:
        response_text = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        response_text = response_text.split("```")[1].split("```")[0].strip()
    
    # Find JSON object
    match = re.search(r'\{[\s\S]*\}', response_text)
    if match:
        json_str = match.group(0)
        
        # Fix common issues
        json_str = json_str.replace(': True', ': true').replace(': False', ': false').replace(': None', ': null')
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)  # trailing commas
        
        # Fix unclosed brackets
        open_b = json_str.count('{') - json_str.count('}')
        open_s = json_str.count('[') - json_str.count(']')
        json_str += ']' * max(0, open_s) + '}' * max(0, open_b)
        
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error: {e}")
    
    return _get_fallback_json()


def _get_fallback_json() -> Dict[str, Any]:
    """Minimal fallback JSON."""
    return {
        "scene": "Professional studio",
        "subjects": [{"description": "Product as shown", "position": "center", "preservation": "strict"}],
        "style": "Commercial photography",
        "lighting": {"type": "soft studio", "direction": "45 degrees front-left", "quality": "soft"},
        "mood": "Sophisticated",
        "background": {"description": "Clean minimal", "text": None},
        "camera": {"angle": "eye-level", "framing": "mid shot"},
        "color_palette": ["#FFFFFF", "#F5F5F5", "#333333"]
    }


def gemini_node(step_name: str):
    """Create Gemini node for JSON generation."""
    
    # CHANGED: Added 'async'
    async def _node(state: PipelineState) -> Dict[str, Any]:
        logger.info("Generating Flux JSON...")
        
        # Get creative prompt
        creative_prompt = state.get(f"{step_name}_template", "")
        if not creative_prompt:
            raise ValueError(f"Missing creative prompt: {step_name}_template")
        
        # Get user choices (extracted params have HIGHEST priority)
        user_choices = _get_user_choices(state)
        
        # Check for background text in user's original request
        user_prompt = state.get("user_prompt", "")
        background_text = _detect_background_text(user_prompt, user_choices)
        if background_text:
            user_choices["background_text"] = background_text
            logger.info(f"Background text detected: {background_text}")
            print(f"  📝 Background text requested: {background_text}")
        
        # Build prompt
        prompt = FLUX_JSON_PROMPT.format(
            preservation_rules=PRODUCT_PRESERVATION_RULES,
            creative_prompt=creative_prompt,
            preferences=json.dumps(user_choices, indent=2)
        )
        
        logger.info(f"Prompt length: {len(prompt)} chars")
        
        # CHANGED: Added 'await'
        response = await generate_with_gemini(prompt)
        result = parse_json_from_response(response)
        
        # Ensure required fields and apply user choices
        result = _ensure_fields(result, user_choices, background_text)
        
        logger.info("JSON generated successfully")
        return {f"prompt_{step_name}": json.dumps(result)}
    
    return _node


def _detect_background_text(user_prompt: str, user_choices: Dict[str, str]) -> str:
    """Detect and extract background text from user request."""
    # Check if already extracted
    if user_choices.get("background_text"):
        return user_choices["background_text"]
    
    prompt_lower = user_prompt.lower()
    
    # Keywords that indicate background text request
    bg_text_patterns = [
        (r'text\s+(?:saying|reading|that\s+says|with)\s*["\']([^"\']+)["\']', 1),
        (r'["\']([^"\']+)["\']\s+(?:text|written|on\s+(?:wall|background|sign))', 1),
        (r'background\s+text\s*[:\-]?\s*["\']?([^"\']+)["\']?', 1),
        (r'write\s+["\']([^"\']+)["\']', 1),
        (r'(?:neon\s+sign|wall\s+text|sign)\s+(?:saying|with|reading)\s*["\']?([^"\']+)["\']?', 1),
    ]
    
    for pattern, group in bg_text_patterns:
        match = re.search(pattern, user_prompt, re.IGNORECASE)
        if match:
            return match.group(group).strip()
    
    # Check for explicit mentions without quotes
    if any(kw in prompt_lower for kw in ["background text", "text on wall", "neon sign", "wall text", "text in background"]):
        # Try to find any quoted text
        quoted = re.findall(r'["\']([^"\']+)["\']', user_prompt)
        if quoted:
            return quoted[0]
    
    return ""


def _get_user_choices(state: PipelineState) -> Dict[str, str]:
    """Get user choices from state - extracted params have HIGHEST priority."""
    choices = {}
    
    # From MCQ preferences first (lower priority)
    prefs_json = state.get("user_preferences", "")
    if prefs_json:
        try:
            prefs = json.loads(prefs_json)
            for k, v in prefs.items():
                if v and not k.endswith("_priority") and not k.endswith("_source"):
                    choices[k] = str(v)
        except:
            pass
    
    # From extracted params (HIGHEST priority - overrides MCQ)
    params_json = state.get("extracted_params", "")
    if params_json:
        try:
            params = json.loads(params_json)
            for k, v in params.items():
                if v and not k.startswith("_"):
                    choices[k] = str(v)  # Override MCQ choices
        except:
            pass
    
    return choices


def _ensure_fields(result: Dict[str, Any], user_choices: Dict[str, str], background_text: str) -> Dict[str, Any]:
    """Ensure result has required fields and applies user choices with correct priority."""
    
    # Apply ALL user choices (these are HIGHEST priority from extracted params)
    if user_choices.get("scene"):
        if isinstance(result.get("scene"), dict):
            result["scene"]["description"] = user_choices["scene"]
            result["scene"]["user_specified"] = True
        else:
            result["scene"] = {"description": user_choices["scene"], "user_specified": True}
    
    if user_choices.get("lighting_type"):
        if isinstance(result.get("lighting"), dict):
            result["lighting"]["type"] = user_choices["lighting_type"]
            result["lighting"]["user_specified"] = True
        else:
            result["lighting"] = {"type": user_choices["lighting_type"], "user_specified": True}
    
    if user_choices.get("lighting_direction"):
        if isinstance(result.get("lighting"), dict):
            result["lighting"]["direction"] = user_choices["lighting_direction"]
        else:
            result["lighting"] = {"direction": user_choices["lighting_direction"]}
    
    if user_choices.get("style_category"):
        if isinstance(result.get("style"), dict):
            result["style"]["category"] = user_choices["style_category"]
            result["style"]["user_specified"] = True
        else:
            result["style"] = {"category": user_choices["style_category"], "user_specified": True}
    
    if user_choices.get("camera_angle"):
        if isinstance(result.get("camera"), dict):
            result["camera"]["angle"] = user_choices["camera_angle"]
            result["camera"]["user_specified"] = True
        else:
            result["camera"] = {"angle": user_choices["camera_angle"], "user_specified": True}
    
    if user_choices.get("camera_position"):
        if isinstance(result.get("camera"), dict):
            result["camera"]["position"] = user_choices["camera_position"]
        else:
            result["camera"] = {"position": user_choices["camera_position"]}
    
    if user_choices.get("mood"):
        if isinstance(result.get("mood"), dict):
            result["mood"]["atmosphere"] = user_choices["mood"]
            result["mood"]["user_specified"] = True
        else:
            result["mood"] = {"atmosphere": user_choices["mood"], "user_specified": True}
    
    if user_choices.get("color_palette"):
        if isinstance(result.get("color_palette"), dict):
            result["color_palette"]["mood"] = user_choices["color_palette"]
            result["color_palette"]["user_specified"] = True
        else:
            result["color_palette"] = {"mood": user_choices["color_palette"], "user_specified": True}
    
    if user_choices.get("aspect_ratio"):
        result["aspect_ratio"] = user_choices["aspect_ratio"]
    
    if user_choices.get("depth_of_field"):
        if isinstance(result.get("camera"), dict):
            result["camera"]["depth_of_field"] = user_choices["depth_of_field"]
        else:
            result["camera"] = {"depth_of_field": user_choices["depth_of_field"]}
    
    # CRITICAL: Handle background text
    if background_text:
        if isinstance(result.get("background"), dict):
            result["background"]["text"] = background_text
            result["background"]["text_style"] = "prominent, visible, integrated into scene"
        else:
            result["background"] = {
                "description": result.get("background", "Clean background"),
                "text": background_text,
                "text_style": "prominent, visible, integrated into scene"
            }
        # Also add to scene description to reinforce
        if isinstance(result.get("scene"), dict):
            result["scene"]["background_text"] = f"Include visible text '{background_text}' in the background"
        logger.info(f"Background text added to JSON: {background_text}")
    
    # Ensure subjects has preservation
    if "subjects" in result and isinstance(result["subjects"], list):
        for subj in result["subjects"]:
            if isinstance(subj, dict):
                subj["preservation"] = "strict - product must match input exactly"
    else:
        result["subjects"] = [{"description": "Product", "position": "center", "preservation": "strict"}]
    
    # Ensure color_palette
    if "color_palette" not in result:
        result["color_palette"] = {"mood": "balanced", "hex_codes": ["#FFFFFF", "#F5F5F5", "#333333"]}
    
    # Track what was applied
    result["user_choices_applied"] = [f"{k}: {v}" for k, v in user_choices.items() if v]
    
    return result


def get_all_user_choices(state: PipelineState) -> Dict[str, Any]:
    """Get all user choices - used by prompt_generation."""
    choices = _get_user_choices(state)
    return {
        "user_specified": choices,
        "mcq_choices": {},
        "all_applied": [{"parameter": k, "value": v, "priority": "HIGHEST", "source": "user"} for k, v in choices.items()]
    }