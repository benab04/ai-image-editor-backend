"""Style extraction from reference images - optimized for speed."""

import logging
from typing import Dict, Any
from app.poster.modules.qwen_vl_utils import generate_with_qwen_vl_json
from app.poster.prompts.tier_system import REFERENCE_STYLE_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


# CHANGED: Added 'async'
async def extract_style_from_reference(reference_image_base64: str, quick_mode: bool = True) -> Dict[str, str]:

    if not reference_image_base64:
        return {}
    
    try:
        print("  🎨 Analyzing reference image style...")
        logger.info("Analyzing reference image style...")
        
        # SPEED: Use lower max_tokens for faster response
        max_tokens = 512 if quick_mode else 1024
        
        # CHANGED: Added 'await'
        result = await generate_with_qwen_vl_json(
            REFERENCE_STYLE_EXTRACTION_PROMPT, 
            reference_image_base64, 
            max_tokens=max_tokens
        )
        
        if result:
            style_params = {k: v for k, v in result.items() if v and v != "null" and v != ""}
            
            if style_params:
                print("  ✓ Style extracted from reference")
                for k, v in list(style_params.items())[:5]:  # Only show first 5
                    print(f"    • {k}: {v}")
                return style_params
        
        return {}
        
    except Exception as e:
        logger.error(f"Error extracting style from reference: {e}")
        return {}