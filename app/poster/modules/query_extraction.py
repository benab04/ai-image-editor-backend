"""
Query Extraction Module - Extract parameters from user's initial query.
Uses JSON-ized prompts with confidence levels.
Also analyzes product images to extract product details for preservation.
"""

import json
import logging
from typing import Dict, Any, Optional, Set

from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.modules.qwen_vl_utils import generate_with_qwen_vl_json
from app.poster.prompts.tier_system import EXTRACTION_PROMPT, TIER_1_PARAMETERS, TIER_2_PARAMETERS, PRODUCT_DETAILS_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


def extract_product_details(image_base64: Optional[str]) -> Dict[str, Any]:
    """
    Analyze product image to extract product details for preservation.
    Uses Qwen VL to identify product characteristics.
    """
    if not image_base64:
        return {}
    
    try:
        logger.info("Analyzing product image for preservation details...")
        print("  🔍 Analyzing product image...")
        
        result = generate_with_qwen_vl_json(PRODUCT_DETAILS_EXTRACTION_PROMPT, image_base64, max_tokens=1024)
        
        if result:
            print("  ✓ Product details extracted:")
            for k, v in result.items():
                if v:
                    print(f"    • {k}: {v}")
            return result
        
        return {}
        
    except Exception as e:
        logger.error(f"Error extracting product details: {e}")
        print(f"  ⚠️ Failed to extract product details: {e}")
        return {}


def extract_query_parameters(user_prompt: str, image_base64: Optional[str] = None) -> Dict[str, Any]:
    """
    Extract parameters from user's query with confidence levels.
    Also analyzes product image if provided.
    Returns a flat dict for backward compatibility.
    """
    try:
        logger.info("Extracting parameters from user query...")
        
        # Extract from text query (Gemini - text only)
        prompt = EXTRACTION_PROMPT.format(user_prompt=user_prompt)
        response_text = generate_with_gemini(prompt, image_base64)  # image_base64 ignored by Gemini
        
        # Clean response - handle Qwen output format
        response_text = response_text.strip()
        
        # Remove any prefix text before JSON
        if "{" in response_text:
            # Find first { and last }
            first_brace = response_text.find("{")
            last_brace = response_text.rfind("}")
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                response_text = response_text[first_brace:last_brace + 1]
        
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            parts = response_text.split("```")
            # Find the part with JSON
            for part in parts:
                if "{" in part and "extracted_parameters" in part:
                    response_text = part.strip()
                    break
        
        # Remove any trailing text after JSON
        if "}" in response_text:
            last_brace = response_text.rfind("}")
            response_text = response_text[:last_brace + 1]
        
        result = json.loads(response_text)
        
        # Handle new JSON format with nested structure
        if "extracted_parameters" in result:
            extracted = _flatten_extracted(result["extracted_parameters"])
        else:
            extracted = result
        
        # Extract product details from image if provided
        product_details = {}
        if image_base64:
            product_details = extract_product_details(image_base64)
            # Add product details with special prefix to avoid conflicts
            if product_details:
                extracted["_product_details"] = product_details
                logger.info(f"Product details extracted: {list(product_details.keys())}")
        
        # Filter out empty values for logging
        non_empty = {k: v for k, v in extracted.items() if v and not k.startswith("_")}
        logger.info(f"Extracted parameters: {list(non_empty.keys())}")
        
        if non_empty:
            print(f"📋 Extracted from user request:")
            for k, v in non_empty.items():
                print(f"   • {k}: {v}")
        
        return extracted
        
    except Exception as e:
        logger.error(f"Error extracting query parameters: {e}")
        return _get_empty_parameters()


def _flatten_extracted(params: Dict[str, Any]) -> Dict[str, str]:
    """Flatten nested extraction format to simple key-value."""
    flat = {}
    
    for key, val in params.items():
        if isinstance(val, dict):
            value = val.get("value")
            if value and value != "null":
                flat[key] = str(value)
        elif val and val != "null":
            flat[key] = str(val)
    
    return flat


def _get_empty_parameters() -> Dict[str, str]:
    """Return empty parameter dict."""
    return {
        "subject": "",
        "scene": "",
        "camera_framing": "",
        "camera_angle": "",
        "composition": "",
        "lighting_type": "",
        "lighting_direction": "",
        "style_category": "",
        "color_palette": "",
        "mood": "",
        "props": "",
        "time_of_day": "",
        "background": ""
    }


def get_specified_tier1_params(extracted: Dict[str, Any]) -> Set[str]:
    """Get set of TIER-1 parameters that user already specified."""
    specified = set()
    
    # Map extracted fields to tier-1 parameter names
    if extracted.get("scene") or extracted.get("background"):
        specified.add("scene")
    
    if extracted.get("camera_framing"):
        specified.add("camera_framing")
    
    if extracted.get("camera_angle"):
        specified.add("camera_angle")
    
    if extracted.get("composition"):
        specified.add("composition")
    
    if extracted.get("lighting_type"):
        specified.add("lighting_type")
    
    if extracted.get("lighting_direction"):
        specified.add("lighting_direction")
    
    if extracted.get("style_category"):
        specified.add("style_category")
    
    return specified


def get_specified_tier2_params(extracted: Dict[str, Any]) -> Set[str]:
    """Get set of TIER-2 parameters that user already specified."""
    specified = set()
    
    if extracted.get("color_palette"):
        specified.add("color_palette")
    
    if extracted.get("mood"):
        specified.add("mood")
    
    return specified


def get_missing_tier1_params(extracted: Dict[str, Any]) -> list:
    """Get list of TIER-1 parameters that need to be filled."""
    specified = get_specified_tier1_params(extracted)
    
    all_tier1 = {"scene", "camera_framing", "camera_angle", "composition", 
                 "lighting_type", "lighting_direction", "style_category"}
    
    return list(all_tier1 - specified)


def format_extracted_for_prompt(extracted: Dict[str, Any]) -> str:
    """Format extracted parameters for use in prompts."""
    parts = []
    
    # Priority list for known parameters to keep consistent order
    priority_order = [
        "subject", "scene", "background", "camera_framing", "camera_angle", 
        "composition", "lighting_type", "lighting_direction", "style_category", 
        "color_palette", "mood", "props", "time_of_day", "depth_of_field",
        "atmospheric_effects", "background_text", "background_detail", "background_props"
    ]
    
    # Format known parameters first
    for key in priority_order:
        if extracted.get(key):
            # Convert key to readable label (e.g. lighting_type -> LIGHTING TYPE)
            label = key.replace("_", " ").upper()
            parts.append(f"{label}: {extracted[key]} [USER SPECIFIED - HIGHEST PRIORITY]")
    
    # Add any other parameters that weren't in the priority list
    for key, value in extracted.items():
        if key not in priority_order and value and not key.startswith("_"):
            label = key.replace("_", " ").upper()
            parts.append(f"{label}: {value} [USER SPECIFIED - HIGHEST PRIORITY]")
    
    if not parts:
        return "No specific parameters extracted from user query."
    
    return "\n".join(parts)


def format_already_specified(extracted: Dict[str, Any]) -> str:
    """Format already specified parameters for MCQ generation."""
    parts = []
    
    for key, value in extracted.items():
        if value:
            parts.append(f"- {key}: {value} [DO NOT ASK ABOUT THIS]")
    
    if not parts:
        return "None - ask about all relevant parameters"
    
    return "\n".join(parts)


def format_as_json(extracted: Dict[str, Any]) -> str:
    """Format extracted parameters as JSON for prompts."""
    non_empty = {k: v for k, v in extracted.items() if v}
    
    if not non_empty:
        return "{}"
    
    formatted = {}
    for key, value in non_empty.items():
        formatted[key] = {
            "value": value,
            "priority": "HIGHEST",
            "source": "user_explicitly_stated",
            "must_apply": True
        }
    
    return json.dumps(formatted, indent=2)
