"""
Query Extraction Module - Extract parameters from user's initial query.
Uses JSON-ized prompts with confidence levels.
Also analyzes product images to extract product details for preservation.
Supports parallel execution of text and image extraction.
"""

import json
import logging
import asyncio
from typing import Dict, Any, Optional, Set

from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.modules.qwen_vl_utils import generate_with_qwen_vl_json
from app.poster.prompts.tier_system import EXTRACTION_PROMPT, PRODUCT_DETAILS_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


# CHANGED: Added 'async'
async def extract_product_details(image_base64: Optional[str]) -> Dict[str, Any]:
    """
    Analyze product image to extract product details for preservation.
    Uses Qwen VL to identify product characteristics (ASYNC).
    """
    if not image_base64:
        return {}
    
    try:
        logger.info("Analyzing product image for preservation details...")
        print("  🔍 Analyzing product image...")
        
        # CHANGED: Added 'await'
        result = await generate_with_qwen_vl_json(PRODUCT_DETAILS_EXTRACTION_PROMPT, image_base64, max_tokens=1024)
        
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


# CHANGED: Added 'async'
async def extract_text_parameters(user_prompt: str) -> Dict[str, Any]:
    """
    Extract parameters from user's text query only (Agent 1) (ASYNC).
    Uses LLM to parse the user's intent.
    Returns a flat dict of extracted parameters.
    """
    try:
        logger.info("Agent 1: Extracting parameters from user query text...")
        print("  🔤 Agent 1: Analyzing user query text...")
        
        # Extract from text query (Gemini - text only)
        prompt = EXTRACTION_PROMPT.format(user_prompt=user_prompt)
        
        # CHANGED: Added 'await'
        response_text = await generate_with_gemini(prompt)
        
        # Clean response - handle Qwen output format
        response_text = response_text.strip()
        
        # Remove any prefix text before JSON
        if "{" in response_text:
            first_brace = response_text.find("{")
            last_brace = response_text.rfind("}")
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                response_text = response_text[first_brace:last_brace + 1]
        
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            parts = response_text.split("```")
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
        
        # Filter out empty values for logging
        non_empty = {k: v for k, v in extracted.items() if v and not k.startswith("_")}
        logger.info(f"Agent 1 completed: Extracted {len(non_empty)} parameters")
        print(f"  ✓ Agent 1: Extracted {len(non_empty)} text parameters")
        
        return extracted
        
    except Exception as e:
        logger.error(f"Agent 1 error extracting text parameters: {e}")
        print(f"  ⚠️ Agent 1 failed: {e}")
        return _get_empty_parameters()


# CHANGED: Added 'async'
async def extract_parameters_parallel(user_prompt: str, image_base64: Optional[str] = None) -> Dict[str, Any]:
    """
    Run text extraction and image analysis in parallel using two agents (ASYNC).
    Agent 1: Extract text parameters (LLM)
    Agent 2: Analyze product image (Qwen VL)
    
    Returns merged results when both agents complete.
    """
    logger.info("Starting parallel extraction with 2 agents...")
    print("  🚀 Starting parallel extraction agents...")
    
    # Create coroutines for parallel execution
    tasks = [extract_text_parameters(user_prompt)]
    
    if image_base64:
        tasks.append(extract_product_details(image_base64))
        
        # CHANGED: Use asyncio.gather to run tasks concurrently
        results = await asyncio.gather(*tasks)
        text_params, product_details = results[0], results[1]
    else:
        # Only text extraction
        text_params = await tasks[0]
        product_details = {}
    
    # Merge results
    if product_details:
        text_params["_product_details"] = product_details
        logger.info(f"Merged product details: {list(product_details.keys())}")
    
    # Log final merged results
    non_empty = {k: v for k, v in text_params.items() if v and not k.startswith("_")}
    if non_empty:
        print(f"📋 Extracted from user request:")
        for k, v in non_empty.items():
            print(f"   • {k}: {v}")
    
    logger.info(f"Parallel extraction complete: {len(non_empty)} parameters")
    print(f"  ✓ Both agents completed - merged {len(non_empty)} parameters")
    
    return text_params


# CHANGED: Added 'async' (This replaces the sync version)
async def extract_query_parameters(user_prompt: str, image_base64: Optional[str] = None) -> Dict[str, Any]:
    """
    Extract parameters from user's query with confidence levels.
    Also analyzes product image if provided.
    Returns a flat dict for backward compatibility.
    """
    try:
        logger.info("Extracting parameters from user query (sequential)...")
        
        # Extract text parameters
        extracted = await extract_text_parameters(user_prompt)
        
        # Extract product details from image if provided
        if image_base64:
            product_details = await extract_product_details(image_base64)
            if product_details:
                extracted["_product_details"] = product_details
                logger.info(f"Product details extracted: {list(product_details.keys())}")
        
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
    
    priority_order = [
        "subject", "scene", "background", "camera_framing", "camera_angle", 
        "composition", "lighting_type", "lighting_direction", "style_category", 
        "color_palette", "mood", "props", "time_of_day", "depth_of_field",
        "atmospheric_effects", "background_text", "background_detail", "background_props"
    ]
    
    for key in priority_order:
        if extracted.get(key):
            label = key.replace("_", " ").upper()
            parts.append(f"{label}: {extracted[key]} [USER SPECIFIED - HIGHEST PRIORITY]")
    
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