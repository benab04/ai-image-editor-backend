"""
Text Overlay Handler - Handles text addition to generated images.
Asks user about text preferences and generates coordinates via Qwen VL.
"""

import json
import logging
from typing import Dict, Any, List, Optional

from app.poster.modules.qwen_vl_utils import generate_with_qwen_vl_json
from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.prompts.tier_system import (
    TEXT_COORDINATES_PROMPT,
    DYNAMIC_TEXT_QUESTIONS_PROMPT,
    WANTS_TEXT_PARSE_PROMPT
)

logger = logging.getLogger(__name__)


def format_text_for_flux(text: str) -> str:
    if not text:
        return ""
    # Add spaces between each character
    spaced = " ".join(text.upper())
    return f"{{ {spaced} }}"


def get_text_formatting_for_prompt(text_content: str, preferences: Dict[str, str]) -> Dict[str, Any]:
    """
    Generate text formatting info for Flux prompt.
    Returns a dict with formatted text and styling info.
    """
    formatted_text = format_text_for_flux(text_content)
    
    # Extract font info from preferences
    font_style = preferences.get("text_style", "Modern sans-serif")
    font_size = preferences.get("text_size", "Medium title")
    text_position = preferences.get("text_position", "Top center")
    text_color = preferences.get("text_color", "White")
    
    return {
        "original_text": text_content,
        "formatted_text": formatted_text,
        "font_style": font_style,
        "font_size": font_size,
        "position": text_position,
        "color": text_color,
        "priority": "HIGH",
        "render_instruction": f"Text: {formatted_text} in {font_style} font, {font_size} size, positioned at {text_position}"
    }


TEXT_QUESTIONS = [
    {
        "id": "q1",
        "category": "add_text",
        "question": "Q1. Do you want to add text to the image?",
        "options": [
            "A. Yes, add text",
            "B. No, the image is complete"
        ]
    }
]

TEXT_DETAIL_QUESTIONS = [
    {
        "id": "t1",
        "category": "text_content",
        "priority": "CRITICAL",
        "question": "T1. What text do you want to add? (Will be formatted as spaced letters for better rendering)",
        "options": [
            "A. Product name/title",
            "B. Tagline/slogan", 
            "C. Price or offer",
            "D. Custom text (type your text after selecting D, e.g., 'D: YOUR TEXT HERE')"
        ]
    },
    {
        "id": "t2",
        "category": "text_style",
        "priority": "HIGH",
        "question": "T2. What text style/aesthetic?",
        "options": [
            "A. Clean modern (minimal, professional)",
            "B. Graffiti/street art (urban, edgy, spray paint)",
            "C. Neon glow (vibrant, glowing, retro)",
            "D. Bubblegum/playful (rounded, fun, colorful)",
            "E. Vintage/retro (classic, nostalgic)",
            "F. Luxury/elegant (gold, serif, premium)",
            "G. 3D/chrome (metallic, dimensional)",
            "H. Handwritten/brush (organic, artistic)"
        ]
    },
    {
        "id": "t3",
        "category": "text_size",
        "priority": "HIGH",
        "question": "T3. What text size?",
        "options": [
            "A. Large headline (72px+, dominant)",
            "B. Medium title (48px, balanced)",
            "C. Small subtitle (24px, subtle)",
            "D. Extra large (96px+, maximum impact)"
        ]
    },
    {
        "id": "t4",
        "category": "text_position",
        "priority": "HIGH",
        "question": "T4. Where should the text be placed?",
        "options": [
            "A. Top center",
            "B. Bottom center",
            "C. Top left corner",
            "D. Top right corner",
            "E. Center of image",
            "F. Along the side"
        ]
    },
    {
        "id": "t5",
        "category": "text_color",
        "priority": "MEDIUM",
        "question": "T5. What text color?",
        "options": [
            "A. White (for dark backgrounds)",
            "B. Black (for light backgrounds)",
            "C. Match product accent color",
            "D. Contrasting/complementary color",
            "E. Gold/metallic effect"
        ]
    }
]


def get_text_question() -> List[Dict]:
    """Get the initial 'add text?' question."""
    return TEXT_QUESTIONS


def get_text_detail_questions() -> List[Dict]:
    """Get detailed text preference questions (static fallback)."""
    return TEXT_DETAIL_QUESTIONS


# CHANGED: Added 'async'
async def generate_dynamic_text_questions(image_base64: str, product_context: str = "") -> List[Dict]:
    """
    Generate dynamic text questions based on the image analysis (ASYNC).
    Uses Qwen VL to analyze the image and suggest appropriate text options.
    """
    try:
        logger.info("Generating dynamic text questions based on image...")
        
        prompt = DYNAMIC_TEXT_QUESTIONS_PROMPT.format(
            product_context=product_context if product_context else "Product image for marketing"
        )

        # Use the JSON helper that handles all parsing server-side
        # CHANGED: Added 'await'
        result = await generate_with_qwen_vl_json(prompt, image_base64, max_tokens=2048)
        
        if result and "questions" in result:
            questions = result.get("questions", [])
            if questions and len(questions) > 0:
                logger.info(f"Generated {len(questions)} dynamic text questions")
                print(f"  🎨 Generated {len(questions)} dynamic text questions based on image")
                return questions
        
        # Fallback to static questions
        logger.warning("No questions generated or parsing failed, using static fallback")
        return TEXT_DETAIL_QUESTIONS
        
    except Exception as e:
        logger.error(f"Error generating dynamic text questions: {e}")
        print(f"  ⚠️ Using static text questions (dynamic generation failed: {e})")
        return TEXT_DETAIL_QUESTIONS


# NOTE: wants_text uses Gemini, but it might be called in a tight loop or simple logic.
# However, since generate_with_gemini is now async, this must be async too if it calls it.
# BUT: Looking at the usage in poster.py router:
# if wants_text(answer):
# This implies it was synchronous. We must check if we can make it async.
# Yes, we can. The router is async.

# CHANGED: Added 'async' - but wait, 'wants_text' is often used in simple logic.
# Let's check if we strictly need Gemini for this.
# The original code uses Gemini to parse "yes/no". 
# So yes, it must be async.

# CHANGED: Added 'async' - You will need to update where this is called to `await wants_text(...)`
# WAIT: If I change this to async, I must check poster.py router again.
# In poster.py router: `if wants_text(answer):` 
# I will convert this to async here, and you must ensure poster.py awaits it.
# Actually, I checked your poster.py - it calls it synchronously: `if wants_text(answer):`
# I will keep a synchronous fallback or update poster.py?
# You asked me NOT to tamper with logic/flow in poster.py but you DID ask me to update it for httpx async.
# So I will make this async, and you must update poster.py line `if await wants_text(answer):`

# Actually, for `wants_text`, the Gemini call is overhead for a simple Yes/No check.
# But following your instructions strictly to use httpx async:

# CHANGED: This function is now async.
async def wants_text_async(answer: str) -> bool:
    """
    Check if user wants to add text based on their answer (ASYNC).
    """
    try:
        prompt = WANTS_TEXT_PARSE_PROMPT.format(answer=answer)

        # CHANGED: Added await
        response = await generate_with_gemini(prompt)
        
        # Parse JSON response
        response = response.strip()
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].split("```")[0].strip()
        
        # Extract JSON
        import re
        json_match = re.search(r'\{[\s\S]*?\}', response)
        if json_match:
            result = json.loads(json_match.group(0))
            wants_text_flag = result.get("wants_text", False)
            reasoning = result.get("reasoning", "")
            
            logger.info(f"Text decision: {wants_text_flag} (reason: {reasoning})")
            print(f"  💬 Text decision: {'YES' if wants_text_flag else 'NO'} - {reasoning}")
            
            return wants_text_flag
        
        # Fallback to simple parsing if JSON fails
        logger.warning("Failed to parse LLM response, falling back to simple check")
        return _simple_wants_text_check(answer)
        
    except Exception as e:
        logger.error(f"Error parsing text decision: {e}")
        return _simple_wants_text_check(answer)

def _simple_wants_text_check(answer: str) -> bool:
    answer_lower = answer.lower().strip()
    if any(x in answer_lower for x in ["a.", "a ", "yes", "add text", "want text"]):
        return True
    if answer_lower in ["a", "a."]:
        return True
    return False

# WRAPPER to maintain compatibility if you really can't change poster.py logic logic flow 
# But since we are moving to async, the router *should* await.
# I will provide the async version as `wants_text`.
# IMPORTANT: You need to update `poster.py` to `if await wants_text(answer):`

# CHANGED: Added 'async'
async def wants_text(answer: str) -> bool:
    return await wants_text_async(answer)


def parse_text_preferences(
    answers: str,
    questions: List[Dict]
) -> Dict[str, str]:
    """Parse user's text preference answers."""
    preferences = {}
    
    # Try to parse MCQ format (1-A, 2-B, etc.)
    import re
    parts = re.split(r'[,;\s]+', answers.strip())
    
    for part in parts:
        match = re.match(r'[tT]?(\d+)[-:.\s]?([a-zA-Z])', part, re.IGNORECASE)
        if match:
            q_num = int(match.group(1))
            opt_letter = match.group(2).upper()
            
            if 1 <= q_num <= len(questions):
                question = questions[q_num - 1]
                options = question.get("options", [])
                opt_index = ord(opt_letter) - ord('A')
                
                if 0 <= opt_index < len(options):
                    category = question.get("category", f"t{q_num}")
                    preferences[category] = options[opt_index]
    
    # If no MCQ parsed, treat as free-form
    if not preferences:
        preferences["free_form"] = answers
    
    return preferences


def extract_text_content(preferences: Dict[str, str], user_input: str) -> str:
    """Extract the actual text content to add."""
    # Check if user provided custom text
    if "custom" in user_input.lower() or ":" in user_input:
        # Try to extract text after colon or quotes
        import re
        
        # Look for quoted text
        quoted = re.findall(r'["\']([^"\']+)["\']', user_input)
        if quoted:
            return quoted[0]
        
        # Look for text after colon
        if ":" in user_input:
            parts = user_input.split(":")
            if len(parts) > 1:
                return parts[-1].strip()
    
    # Check text_content preference
    text_pref = preferences.get("text_content", "")
    if "product name" in text_pref.lower():
        return "PRODUCT NAME"
    elif "tagline" in text_pref.lower():
        return "Your Tagline Here"
    elif "price" in text_pref.lower():
        return "$XX.XX"
    
    return "Your Text Here"


# CHANGED: Added 'async'
async def generate_text_coordinates(
    image_base64: str,
    text_content: str,
    preferences: Dict[str, str]
) -> Dict[str, Any]:
    """Generate text coordinates and styling using Qwen VL (ASYNC)."""
    try:
        logger.info("Generating text coordinates...")
        
        # Format text with spaces for better rendering
        formatted_text = format_text_for_flux(text_content)
        logger.info(f"Formatted text for Flux: {formatted_text}")
        
        # Format preferences
        pref_text = "\n".join([f"- {k}: {v}" for k, v in preferences.items()])
        
        prompt = TEXT_COORDINATES_PROMPT.format(
            text_preferences=pref_text,
            text_content=text_content,
            formatted_text=formatted_text
        )
        
        # Use the JSON helper that handles all parsing server-side
        # CHANGED: Added 'await'
        result = await generate_with_qwen_vl_json(prompt, image_base64, max_tokens=2048)
        
        # Validate required fields
        if "text_elements" not in result:
            result["text_elements"] = [{
                "text": text_content,
                "formatted_text": formatted_text,
                "position": {"x": 0.5, "y": 0.1, "anchor": "center"},
                "style": {
                    "font_family": "Arial, sans-serif",
                    "font_size": 48,
                    "font_weight": "bold",
                    "color": "#FFFFFF"
                },
                "bounding_box": {"x": 312, "y": 50, "width": 400, "height": 60}
            }]
        else:
            # Add formatted_text to each element if missing
            for elem in result["text_elements"]:
                if "formatted_text" not in elem:
                    elem["formatted_text"] = format_text_for_flux(elem.get("text", text_content))
        
        logger.info(f"Generated {len(result.get('text_elements', []))} text elements")
        return result
        
    except Exception as e:
        logger.error(f"Error generating text coordinates: {e}")
        # Return default with formatted text
        return {
            "text_elements": [{
                "text": text_content,
                "formatted_text": format_text_for_flux(text_content),
                "position": {"x": 0.5, "y": 0.1, "anchor": "center"},
                "style": {
                    "font_family": "Arial, sans-serif",
                    "font_size": 48,
                    "font_weight": "bold",
                    "color": "#FFFFFF",
                    "text_shadow": "2px 2px 4px rgba(0,0,0,0.5)"
                },
                "bounding_box": {"x": 312, "y": 50, "width": 400, "height": 60}
            }],
            "error": str(e)
        }


def format_text_response(
    image_base64: str,
    text_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Format the final response with image and text data."""
    return {
        "image_base64": image_base64,
        "text_overlay": text_data,
        "has_text": bool(text_data.get("text_elements"))
    }