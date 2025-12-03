"""Conversation handler - LLM-generated MCQs with rich options and custom answer support."""

import json
import logging
from typing import Dict, Any, List, Optional

from app.poster.modules.gemini_utils import generate_with_gemini
from app.poster.prompts.tier_system import MCQ_GENERATION_PROMPT, EVALUATE_ANSWERS_PROMPT

logger = logging.getLogger(__name__)

MAX_QUESTION_ROUNDS = 2


async def generate_initial_mcqs(
    user_prompt: str,
    extracted_params: Dict[str, Any],
    image_base64: Optional[str] = None
) -> List[Dict]:
    """
    Generate MCQ questions using LLM based on user query (ASYNC).
    LLM chooses which categories to ask about AND generates relevant options.
    """
    try:
        logger.info("Generating MCQs via LLM based on user request...")
        print("  🤖 LLM generating personalized questions...")
        
        # Get already specified params
        specified = {k: v for k, v in extracted_params.items() if v and not k.startswith("_")}
        
        prompt = MCQ_GENERATION_PROMPT.format(
            user_prompt=user_prompt,
            already_specified=json.dumps(specified, indent=2) if specified else "{}"
        )
        
        # CHANGED: Added await (Assumes gemini_utils is updated to async)
        response = await generate_with_gemini(prompt, image_base64)
        result = _parse_json(response)
        
        questions = result.get("questions", []) if isinstance(result, dict) else result if isinstance(result, list) else []
        
        if questions and len(questions) >= 2:
            logger.info(f"LLM generated {len(questions)} personalized MCQ questions")
            print(f"  ✓ Generated {len(questions)} questions tailored to your request")
            return questions
        
        # If LLM returned too few questions, try again with more explicit prompt
        logger.warning(f"LLM returned only {len(questions)} questions, retrying...")
        print("  ⚠️ Retrying question generation...")
        
        retry_prompt = f"""Generate MCQ questions for product photography.

User wants: "{user_prompt}"
Already specified (SKIP): {json.dumps(specified) if specified else "nothing"}

Generate 2-8 questions based on how much info is missing. Each question needs:
- id: "q1", "q2", etc.
- category: scene/lighting_type/style_category/camera_angle/color_palette/mood/etc.
- question: Clear question text
- options: Array of 4-5 options (A-D or A-E) - NO "Custom" option

Example format:
{{"questions": [
  {{"id": "q1", "category": "scene", "question": "Q1. Where should the product be?", 
    "options": [
      {{"key": "A", "value": "Studio white backdrop", "effect": "clean"}},
      {{"key": "B", "value": "Dark moody studio", "effect": "dramatic"}},
      {{"key": "C", "value": "Kitchen setting", "effect": "lifestyle"}},
      {{"key": "D", "value": "Marble surface", "effect": "luxury"}}
    ]}}
]}}

Generate questions with 4-5 options RELEVANT to "{user_prompt}".
Return ONLY valid JSON."""

        # CHANGED: Added await
        retry_response = await generate_with_gemini(retry_prompt, image_base64)
        retry_result = _parse_json(retry_response)
        retry_questions = retry_result.get("questions", [])
        
        if retry_questions and len(retry_questions) >= 2:
            logger.info(f"Retry succeeded: {len(retry_questions)} questions")
            print(f"  ✓ Generated {len(retry_questions)} questions")
            return retry_questions
        
        # Final fallback
        logger.warning("LLM MCQ generation failed, using defaults")
        print("  ⚠️ Using default questions")
        return _get_default_mcqs(extracted_params)
        
    except Exception as e:
        logger.error(f"MCQ generation error: {e}")
        print(f"  ❌ Error: {e}, using defaults")
        return _get_default_mcqs(extracted_params)


async def evaluate_user_answer(
    user_prompt: str,
    user_answer: str,
    extracted_params: Dict[str, Any],
    questions: List[Dict],
    current_round: int,
    image_base64: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluate user's answer - supports MCQ selections AND custom text answers (ASYNC).
    Uses LLM to parse both structured and free-form responses.
    """
    logger.info(f"Evaluating answer (round {current_round}/{MAX_QUESTION_ROUNDS})...")
    
    try:
        # Build evaluation prompt
        prompt = EVALUATE_ANSWERS_PROMPT.format(
            user_prompt=user_prompt,
            extracted_params=json.dumps({k: v for k, v in extracted_params.items() if v and not k.startswith("_")}),
            questions_json=json.dumps(questions),
            user_answer=user_answer,
            current_round=current_round,
            max_rounds=MAX_QUESTION_ROUNDS
        )
        
        # CHANGED: Added await
        response = await generate_with_gemini(prompt, image_base64)
        result = _parse_json(response)
        
        # Extract preferences
        parsed_prefs = result.get("parsed_preferences", {})
        
        # Flatten preferences
        flat_preferences = {}
        for key, val in parsed_prefs.items():
            if isinstance(val, dict):
                if val.get("value") and val.get("source") != "not_specified":
                    flat_preferences[key] = val.get("value")
            elif val:
                flat_preferences[key] = val
        
        # Check if we need follow-up
        has_enough = result.get("has_enough_info", False)
        need_follow_up = result.get("need_follow_up", False)
        
        # Force completion at max rounds
        if current_round >= MAX_QUESTION_ROUNDS:
            has_enough = True
            need_follow_up = False
        
        return {
            "parsed_preferences": flat_preferences,
            "has_enough_info": has_enough,
            "missing_critical": result.get("missing_critical", []),
            "need_follow_up": need_follow_up and current_round < MAX_QUESTION_ROUNDS,
            "follow_up_focus": result.get("follow_up_focus", "")
        }
        
    except Exception as e:
        logger.error(f"Answer evaluation error: {e}")
        return {"parsed_preferences": {}, "has_enough_info": True, "need_follow_up": False}


async def generate_follow_up_mcqs(
    user_prompt: str,
    current_preferences: Dict[str, Any],
    missing_params: List[str],
    focus_area: str,
    image_base64: Optional[str] = None
) -> List[Dict]:
    """Generate follow-up questions for missing parameters (ASYNC)."""
    try:
        logger.info(f"Generating follow-up MCQs for: {missing_params}")
        
        # Use LLM to generate targeted follow-up questions
        from prompts.tier_system import FOLLOW_UP_MCQ_PROMPT
        
        prompt = FOLLOW_UP_MCQ_PROMPT.format(
            user_prompt=user_prompt,
            current_preferences=json.dumps(current_preferences),
            missing_params=json.dumps(missing_params),
            focus_area=focus_area
        )
        
        # CHANGED: Added await
        response = await generate_with_gemini(prompt, image_base64)
        result = _parse_json(response)
        
        questions = result.get("questions", [])
        if questions:
            return questions[:3]
        
        return _get_follow_up_defaults(missing_params)
        
    except Exception as e:
        logger.error(f"Follow-up generation error: {e}")
        return _get_follow_up_defaults(missing_params)


def merge_preferences(
    extracted_params: Dict[str, Any],
    parsed_preferences: Dict[str, Any]
) -> Dict[str, str]:
    """Merge preferences - extracted params (from user query) override MCQ choices."""
    merged = {}
    
    # MCQ choices first (lower priority)
    for key, value in parsed_preferences.items():
        if value and not key.endswith("_priority"):
            merged[key] = str(value)
    
    # Extracted params override (HIGHEST priority - user explicitly stated)
    for key, value in extracted_params.items():
        if value and not key.startswith("_"):
            merged[key] = str(value)
    
    return merged


def get_structured_preferences(
    extracted_params: Dict[str, Any],
    parsed_preferences: Dict[str, Any]
) -> Dict[str, Any]:
    """Get structured preferences for downstream processing."""
    return {
        "user_specified": {k: v for k, v in extracted_params.items() if v and not k.startswith("_")},
        "user_choices": {k: v for k, v in parsed_preferences.items() if v}
    }


def _parse_json(response: str) -> Any:
    """Parse JSON from response."""
    response = response.strip()
    if "```json" in response:
        response = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        response = response.split("```")[1].split("```")[0].strip()
    
    # Find JSON object
    import re
    match = re.search(r'\{[\s\S]*\}', response)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    
    return {}


def _get_default_mcqs(extracted: Dict[str, Any]) -> List[Dict]:
    """
    Default MCQ questions - 4-5 options per question.
    Used as fallback if LLM fails. Generates only what's needed.
    """
    questions = []
    
    # Scene/Environment
    if not extracted.get("scene") and not extracted.get("background"):
        questions.append({
            "id": "q1",
            "category": "scene",
            "priority": "CRITICAL",
            "question": "Q1. Scene - Where should the product be?",
            "options": [
                {"key": "A", "value": "Professional studio - white/gray backdrop", "effect": "clean, focused"},
                {"key": "B", "value": "Professional studio - dark/black backdrop", "effect": "dramatic, premium"},
                {"key": "C", "value": "Lifestyle setting - modern interior", "effect": "relatable, contextual"},
                {"key": "D", "value": "Minimalist surface - marble/wood/concrete", "effect": "elegant, textured"},
                {"key": "E", "value": "Outdoor - natural environment", "effect": "organic, fresh"}
            ]
        })
    
    # Lighting Type
    if not extracted.get("lighting_type") and not extracted.get("lighting"):
        questions.append({
            "id": "q2",
            "category": "lighting_type",
            "priority": "CRITICAL",
            "question": "Q2. Lighting - What type of light?",
            "options": [
                {"key": "A", "value": "Soft diffused studio light", "effect": "even, professional"},
                {"key": "B", "value": "Hard dramatic light with shadows", "effect": "bold, sculptural"},
                {"key": "C", "value": "Natural window/daylight", "effect": "soft, organic"},
                {"key": "D", "value": "Golden hour/warm sunlight", "effect": "warm, magical"},
                {"key": "E", "value": "Rim/backlight (glowing edges)", "effect": "ethereal, separation"}
            ]
        })
    
    # Style/Aesthetic
    if not extracted.get("style_category") and not extracted.get("style"):
        questions.append({
            "id": "q3",
            "category": "style_category",
            "priority": "CRITICAL",
            "question": "Q3. Style - What visual aesthetic?",
            "options": [
                {"key": "A", "value": "Clean minimalist", "effect": "simple, modern"},
                {"key": "B", "value": "Luxury/premium", "effect": "elegant, high-end"},
                {"key": "C", "value": "Editorial/magazine", "effect": "artistic, curated"},
                {"key": "D", "value": "Cinematic/filmic", "effect": "dramatic, story-driven"},
                {"key": "E", "value": "Lifestyle/authentic", "effect": "relatable, natural"}
            ]
        })
    
    # Camera Angle
    if not extracted.get("camera_angle"):
        questions.append({
            "id": "q4",
            "category": "camera_angle",
            "priority": "HIGH",
            "question": "Q4. Angle - What camera perspective?",
            "options": [
                {"key": "A", "value": "Eye-level (straight on)", "effect": "direct, engaging"},
                {"key": "B", "value": "Slightly elevated (15-30°)", "effect": "natural, approachable"},
                {"key": "C", "value": "High angle (45° down)", "effect": "overview, context"},
                {"key": "D", "value": "Low angle (looking up)", "effect": "powerful, heroic"},
                {"key": "E", "value": "3/4 angled view", "effect": "dynamic, dimensional"}
            ]
        })
    
    # Color Palette
    if not extracted.get("color_palette"):
        questions.append({
            "id": "q5",
            "category": "color_palette",
            "priority": "HIGH",
            "question": "Q5. Colors - What color mood?",
            "options": [
                {"key": "A", "value": "Warm (golden, amber, orange)", "effect": "cozy, inviting"},
                {"key": "B", "value": "Cool (blue, teal, cyan)", "effect": "calm, professional"},
                {"key": "C", "value": "Neutral (white, gray, beige)", "effect": "clean, timeless"},
                {"key": "D", "value": "Vibrant/saturated", "effect": "energetic, bold"},
                {"key": "E", "value": "Match product colors", "effect": "harmonious, cohesive"}
            ]
        })
    
    # Mood
    if not extracted.get("mood"):
        questions.append({
            "id": "q6",
            "category": "mood",
            "priority": "HIGH",
            "question": "Q6. Mood - What feeling/atmosphere?",
            "options": [
                {"key": "A", "value": "Sophisticated/elegant", "effect": "refined, premium"},
                {"key": "B", "value": "Dramatic/bold", "effect": "impactful, memorable"},
                {"key": "C", "value": "Calm/serene", "effect": "peaceful, relaxing"},
                {"key": "D", "value": "Energetic/dynamic", "effect": "exciting, active"}
            ]
        })
    
    # Depth of Field
    if not extracted.get("depth_of_field"):
        questions.append({
            "id": "q7",
            "category": "depth_of_field",
            "priority": "MEDIUM",
            "question": "Q7. Focus - Depth of field?",
            "options": [
                {"key": "A", "value": "Very shallow - heavy background blur", "effect": "dreamy, isolation"},
                {"key": "B", "value": "Shallow - soft background", "effect": "professional, focus"},
                {"key": "C", "value": "Medium - some blur", "effect": "balanced, natural"},
                {"key": "D", "value": "Deep - everything sharp", "effect": "detailed, commercial"}
            ]
        })
    
    # Atmospheric Effects
    if not extracted.get("atmospheric_effects"):
        questions.append({
            "id": "q8",
            "category": "atmospheric_effects",
            "priority": "MEDIUM",
            "question": "Q8. Effects - Any atmospheric elements?",
            "options": [
                {"key": "A", "value": "None (clean image)", "effect": "pure, undistracted"},
                {"key": "B", "value": "Dust particles in light", "effect": "atmospheric, dreamy"},
                {"key": "C", "value": "Fog/haze", "effect": "mysterious, depth"},
                {"key": "D", "value": "Bokeh light orbs", "effect": "magical, festive"}
            ]
        })
    
    return questions


def _get_follow_up_defaults(missing: List[str]) -> List[Dict]:
    """Default follow-up questions for missing parameters."""
    all_defaults = _get_default_mcqs({})
    
    follow_up = []
    for q in all_defaults:
        if q["category"] in missing:
            q["id"] = f"f{len(follow_up)+1}"
            q["question"] = q["question"].replace("Q", "F", 1)
            follow_up.append(q)
            if len(follow_up) >= 3:
                break
    
    return follow_up