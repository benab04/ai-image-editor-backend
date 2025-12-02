# =============================================================================
# TIER SYSTEM - 3-Tier Priority for Product Photography
# =============================================================================

# TIER-1: CRITICAL (Must have for quality output)
TIER_1_PARAMETERS = {
    "subject": {
        "description": "What is the subject, what are they doing, how many",
        "required": True,
        "priority": "VERY CRITICAL",
        "options": ["product bottle on surface", "sneaker floating", "watch with leather strap"],
        "default": None  
    },
    "lighting_direction": {
        "description": "Where light comes from",
        "priority": "HIGH",
        "options": ["front", "45° left", "45° right", "top", "back", "rim", "diffused all around"],
        "default": "45° front-left"
    },
    "scene": {
        "description": "Environment/context - indoor/outdoor/studio/landscape",
        "required": True,
        "priority": "CRITICAL",
        "options": "```be CREATIVE and UNIQUE```",
        "default": "professional studio environment"
    },
    "camera_angle": {
        "description": "Camera perspective",
        "required": True,
        "priority": "HIGH",
        "options": ["eye-level", "low angle", "high angle", "overhead", "3/4 view", "dutch angle",],
        "default": "eye-level"
    },
    "camera_position": {
        "description": "Camera position",
        "required": True,
        "priority": "HIGH",
        "options": ["front", "back", "left", "right", "top", "bottom"],
        "default": "front"
    },
    "lighting_type": {
        "description": "Primary light source",
        "priority": "CRITICAL",
        "options": ["natural", "softbox", "neon", "HDRI", "sunlight", "studio lamp", "rim light", "dramatic"],
        "default": "soft studio lighting"
    },
    "aspect_ratio": {
        "description": "Image dimensions ratio",
        "required": True,
        "priority": "MEDIUM",
        "options": ["1:1", "4:3", "16:9", "9:16", "3:2", "2:3"],
        "default": "2:3"
    },
    "style_category": {
        "description": "Visual style",
        "priority": "CRITICAL",
        "examples": ["photorealistic", "cinematic", "editorial", "commercial", "lifestyle", "hyperreal render", "minimalist"],
        "default": "photorealistic"
    }
}

# =============================================================================
# TIER-2: MEDIUM PRIORITY (Add if user hints, else model can infer)
# =============================================================================

TIER_2_PARAMETERS = {

    "depth_of_field": {
        "description": "Focus depth",
        "priority": "MEDIUM",
        "options": ["shallow (blurred background)", "medium", "deep (everything sharp)"],
        "default": "shallow"
    },
     "mood": {
        "description": "Emotional atmosphere",
        "priority": "HIGH",
        "options": ["sophisticated", "dramatic", "dreamy", "cozy", "moody", "energetic", "calm", "luxurious"],
        "default": "sophisticated"
    },
    "color_palette": {
        "description": "Color grading/tones",
        "priority": "HIGH",
        "options": ["warm tones", "cool tones", "teal-orange", "pastel", "high contrast", "desaturated", "vibrant"],
        "default": "balanced, product-complementary"
    },
    "background_detail": {
        "description": "Background complexity",
        "priority": "CRITICAL",
        "options": ["clean bokeh", "minimalistic", "detailed environment", "gradient", "textured surface"],
        "default": "clean, minimal"
    },
       "background_props": {
        "description": "Additional background elements",
        "priority": "CRITICAL",
        "options": ["plants", "fabric drapes", "reflections", "decorative items"],
        "default": None
    }, 
   
   
}

# TIER-3: OPTIONAL (Fill with defaults if not specified)
TIER_3_PARAMETERS = {
    "composition": {
        "description": "Frame arrangement",
        "priority": "LOW",
        "options": ["centered", "rule of thirds", "symmetrical", "diagonal"],
        "default": "centered"
    },
    "camera_framing": {
        "description": "Shot type",
        "priority": "LOW",
        "options": ["close-up", "mid shot", "wide shot", "macro"],
        "default": "mid shot"
    },
    "atmospheric_effects": {
        "description": "Environmental effects",
        "priority": "OPTIONAL",
        "options": ["none", "dust particles", "light fog", "bokeh orbs", "lens flare"],
        "default": None
    },
}

# =============================================================================
# PRODUCT PRESERVATION RULES
# =============================================================================

PRODUCT_PRESERVATION_RULES = """PRODUCT PRESERVATION (CRITICAL):
- Product colors, materials, textures, labels, logos, shape: KEEP EXACTLY as input
- ALLOWED: Light reflections, rotation, water droplets/condensation ON product
- ALLOWED: Change background, lighting, environment, camera angle
- NOT ALLOWED: Modify product appearance in any way
THE PRODUCT IS SACRED - ONLY TRANSFORM HOW IT'S SEEN, NOT WHAT IT IS."""

PRODUCT_PRESERVATION_RULES_CONDENSED = PRODUCT_PRESERVATION_RULES

# =============================================================================
# EXTRACTION PROMPT - Extract ALL user-specified parameters
# =============================================================================

EXTRACTION_PROMPT = """You are a parameter extraction assistant. Extract photography parameters from the user's request.

USER REQUEST: "{user_prompt}"

TASK: Read the user's request carefully and extract ANY mentioned parameters. These extracted values have HIGHEST PRIORITY and will be used exactly as specified.

PARAMETERS TO LOOK FOR:

1. SCENE/ENVIRONMENT - Where should product be placed?
   Keywords: studio, outdoor, kitchen, marble, wood, beach, forest, table, surface, room, etc.
   Examples: "on marble" → scene: "marble surface"
            "in a forest" → scene: "forest environment"
            "studio shot" → scene: "professional studio"

2. LIGHTING - What type of light?
   Keywords: soft, dramatic, natural, neon, golden hour, rim light, backlight, window light, etc.
   Examples: "dramatic lighting" → lighting_type: "dramatic"
            "natural light" → lighting_type: "natural window light"
            "neon glow" → lighting_type: "neon colored lighting"

3. STYLE - Visual aesthetic?
   Keywords: minimal, luxury, cinematic, editorial, vintage, modern, clean, moody, etc.
   Examples: "luxury look" → style_category: "luxury"
            "cinematic style" → style_category: "cinematic"
            "minimalist" → style_category: "minimalist"

4. CAMERA ANGLE - Perspective?
   Keywords: overhead, flat lay, eye level, low angle, high angle, 45 degree, top down, dutch, tilt, etc.
   Examples: "overhead shot" → camera_angle: "overhead"
            "eye level" → camera_angle: "eye-level"
            "low angle" → camera_angle: "low angle"
            "dutch angle" → camera_angle: "dutch angle"
            "close up" → camera_framing: "close-up"

5. MOOD - Atmosphere/feeling?
   Keywords: elegant, cozy, energetic, calm, mysterious, warm, cool, dramatic, etc.
   Examples: "cozy feel" → mood: "cozy"
            "elegant atmosphere" → mood: "elegant"

6. COLOR PALETTE - Color preferences?
   Keywords: warm, cool, neutral, vibrant, muted, pastel, dark, specific colors, etc.
   Examples: "warm tones" → color_palette: "warm tones"
            "blue and orange" → color_palette: "blue and orange"

7. BACKGROUND TEXT - Any text to appear IN the image?
   Keywords: neon sign, text saying, words on wall, typography, etc.
   Examples: "neon sign saying HELLO" → background_text: "HELLO"
            "graffiti text SALE" → background_text: "SALE"

8. PROPS - Additional objects in scene?
   Keywords: flowers, fabric, water, leaves, smoke, etc.

9. DEPTH OF FIELD - Focus/blur?
   Keywords: blurry background, bokeh, sharp, shallow focus, etc.

10. ATMOSPHERIC EFFECTS - Visual effects?
    Keywords: fog, dust, smoke, lens flare, water droplets, mist, haze, etc.
    Examples: "add mist" → atmospheric_effects: "mist"
             "foggy" → atmospheric_effects: "fog"

OUTPUT FORMAT - Return ONLY this JSON (use null for parameters NOT mentioned):
{{
    "scene": null,
    "lighting_type": null,
    "lighting_direction": null,
    "style_category": null,
    "camera_angle": null,
    "camera_position": null,
    "mood": null,
    "color_palette": null,
    "aspect_ratio": null,
    "depth_of_field": null,
    "background_detail": null,
    "background_props": null,
    "background_text": null,
    "props": null,
    "atmospheric_effects": null
}}

CRITICAL RULES:
- ONLY extract what user EXPLICITLY mentioned
- Use null for anything not mentioned (do NOT guess or infer)
- Keep extracted values concise but descriptive
- These parameters have HIGHEST PRIORITY in the final image

Return ONLY valid JSON, no other text."""

# =============================================================================
# MCQ GENERATION PROMPT - LLM chooses categories AND options based on context
# =============================================================================

MCQ_GENERATION_PROMPT = """You are generating preference questions for product photography.

USER'S REQUEST: "{user_prompt}"
ALREADY SPECIFIED (do NOT ask about these): {already_specified}

YOUR TASK:
1. Analyze the user's request to understand their product and intent
2. Determine how many questions are ACTUALLY NEEDED (2-8 questions)
   - If user gave detailed description: ask fewer questions (2-4)
   - If user was vague: ask more questions (5-8)
   - Skip categories already specified or easily inferred
3. For each question, generate 3-6 TAILORED options relevant to THIS product (dynamic count based on needs)

AVAILABLE CATEGORIES (choose only what's needed):
- scene: Where to photograph (studio types, lifestyle settings, outdoor, surfaces)
- lighting_type: Type of light (studio setups, natural light, dramatic, creative)
- style_category: Visual style (minimal, luxury, editorial, cinematic, lifestyle)
- camera_angle: Perspective (eye-level, high, low, overhead, angled)
- camera_framing: Shot distance (close-up, medium, wide, macro)
- color_palette: Color mood (warm, cool, neutral, vibrant, muted)
- mood: Atmosphere (elegant, dramatic, calm, energetic, cozy)
- background_text: Text in scene - ONLY if relevant to product
- depth_of_field: Focus depth (shallow blur, medium, deep/sharp)
- atmospheric_effects: Effects (dust, fog, bokeh, lens flare) - ONLY if relevant

DECISION LOGIC for question count:
- User said "perfume on marble" → scene is specified, skip scene question
- User said "dramatic lighting" → lighting is specified, skip lighting question
- User gave minimal info like "photograph my product" → ask 6-8 questions
- User gave detailed brief → ask only 2-4 critical missing parameters

FORMAT - Return JSON:
{{
    "questions": [
        {{
            "id": "q1",
            "category": "scene",
            "priority": "CRITICAL",
            "question": "Q1. Scene - Where should the product be photographed?",
            "options": [
                {{"key": "A", "value": "[Best option for this product]", "effect": "[what it achieves]"}},
                {{"key": "B", "value": "[Second option]", "effect": "[effect]"}},
                {{"key": "C", "value": "[Third option]", "effect": "[effect]"}},
                {{"key": "D", "value": "[Fourth option]", "effect": "[effect]"}}
            ]
        }}
    ]
}}

CRITICAL RULES:
- Generate 2-8 questions based on actual need (NOT always maximum)
- Each question has 3-6 options (A-C, A-D, A-E, or A-F) depending on how many meaningful choices exist
- DO NOT include "Custom" or "Other" as an option - users can type custom answers anyway
- OPTIONS MUST BE TAILORED to the user's product, not generic
- Skip categories already in "ALREADY SPECIFIED"
- Be specific in values (not "studio" but "professional studio with white seamless backdrop")

Return ONLY valid JSON."""

# =============================================================================
# CREATIVE PROMPT TEMPLATE
# =============================================================================

CREATIVE_PROMPT_TEMPLATE = """Create a detailed Flux-2 prompt for product photography.

User request: {original_prompt}
User MCQ choices: {mcq_preferences}
Extracted params (HIGHEST PRIORITY - use exactly): {user_requirements}

{preservation_rules}

Write a vivid, detailed prompt (2-3 paragraphs) describing:
- Scene/environment (MUST match user's extracted params if specified)
- Product placement and presentation
- Lighting setup (MUST match user's extracted params if specified)
- Mood/atmosphere
- Style/aesthetic (MUST match user's extracted params if specified)

PRIORITY RULES:
1. User's extracted params = HIGHEST priority - use EXACTLY as specified
2. User's MCQ choices = HIGH priority
3. Use intelligent defaults for unspecified parameters

BACKGROUND TEXT (CRITICAL):
If "background_text" is in extracted params, you MUST include it prominently in the scene description.
Describe how the text appears: on a wall, neon sign, painted surface, digital display, etc.
The text should be clearly visible and integrated into the scene.

Be specific about materials, colors, lighting angles.
Product appearance must match input image exactly."""

# =============================================================================
# FLUX JSON PROMPT
# =============================================================================

FLUX_JSON_PROMPT = """Convert creative direction to Flux-2 JSON.

{preservation_rules}

Creative direction: {creative_prompt}
User preferences (MUST APPLY ALL): {preferences}

CRITICAL: If user preferences contain "background_text", it MUST appear in the background.text field.

Return JSON:
{{
    "scene": {{
        "description": "detailed scene description - include background text location if specified",
        "user_specified": true/false,
        "background_text": "text to render in scene if user requested, else null"
    }},
    "subjects": [{{
        "description": "product description - MUST match input exactly",
        "position": "center/left/right",
        "preservation": "strict - product unchanged"
    }}],
    "style": {{
        "category": "style from user choice",
        "description": "detailed style description"
    }},
    "lighting": {{
        "type": "lighting type from user choice",
        "direction": "direction",
        "quality": "soft/hard/dramatic"
    }},
    "mood": {{
        "atmosphere": "mood description"
    }},
    "background": {{
        "description": "background details",
        "text": "background text if requested, else null"
    }},
    "camera": {{
        "angle": "angle from user choice",
        "framing": "framing type"
    }},
    "color_palette": {{
        "mood": "warm/cool/neutral",
        "hex_codes": ["#hex1", "#hex2", "#hex3"]
    }},
    "user_choices_applied": ["list of applied choices"]
}}

Apply ALL user choices exactly. Return ONLY valid JSON."""

FLUX_JSON_PROMPT_CONDENSED = FLUX_JSON_PROMPT
FLUX_SIMPLE_PROMPT = FLUX_JSON_PROMPT

# =============================================================================
# EVALUATE ANSWERS PROMPT
# =============================================================================

EVALUATE_ANSWERS_PROMPT = """Parse user's MCQ answers - supports both selections AND custom text answers.

User's original request: "{user_prompt}"
ALREADY EXTRACTED (HIGHEST PRIORITY - do NOT override): {extracted_params}
Questions asked: {questions_json}
User's answer: "{user_answer}"
Round: {current_round}/{max_rounds}

PRIORITY RULE: Parameters already extracted from user's original request have HIGHEST priority.
Only fill in parameters that are NOT already extracted.

PARSING RULES:
1. Parse MCQ format: "1-A, 2-B" or "Q1-A Q2-B" or "A, B, C, D" (letters in order)
2. Parse custom answers: "1-K: my custom scene" or "Q3: I want dramatic lighting"
3. If user provides free-form text instead of letter, extract the preference
4. Map each answer to the question's category
5. If a parameter is already in "ALREADY EXTRACTED", keep that value - do NOT override

CRITICAL PARAMETERS (must have for quality):
- scene, lighting_type, style_category, camera_angle

Return JSON:
{{
    "parsed_preferences": {{
        "scene": {{"value": "extracted value or null", "source": "mcq_choice/custom_text/already_extracted/not_specified"}},
        "lighting_type": {{"value": "value", "source": "source"}},
        "lighting_direction": {{"value": "value", "source": "source"}},
        "style_category": {{"value": "value", "source": "source"}},
        "camera_angle": {{"value": "value", "source": "source"}},
        "camera_framing": {{"value": "value", "source": "source"}},
        "color_palette": {{"value": "value", "source": "source"}},
        "mood": {{"value": "value", "source": "source"}},
        "background_text": {{"value": "value", "source": "source"}},
        "depth_of_field": {{"value": "value", "source": "source"}},
        "atmospheric_effects": {{"value": "value", "source": "source"}}
    }},
    "has_enough_info": true/false,
    "missing_critical": ["list of missing critical params - exclude already extracted"],
    "need_follow_up": true/false,
    "follow_up_focus": "what to ask about if follow-up needed"
}}

has_enough_info = true if scene + lighting_type + style_category + camera_angle are set (from ANY source), OR if round >= max_rounds.
Return ONLY valid JSON."""

# =============================================================================
# FOLLOW-UP MCQ PROMPT
# =============================================================================

FOLLOW_UP_MCQ_PROMPT = """Generate follow-up questions for missing parameters: {missing_params}

User's original request: "{user_prompt}"
Current preferences: {current_preferences}
Focus on: {focus_area}

Generate targeted questions ONLY for what's truly missing and important.

Return JSON:
{{
    "questions": [
        {{
            "id": "f1",
            "category": "parameter_name",
            "priority": "CRITICAL/HIGH",
            "question": "F1. Question about missing param?",
            "options": [
                {{"key": "A", "value": "Option tailored to product", "effect": "effect"}},
                {{"key": "B", "value": "Option tailored to product", "effect": "effect"}},
                {{"key": "C", "value": "Option tailored to product", "effect": "effect"}},
                {{"key": "D", "value": "Option tailored to product", "effect": "effect"}}
            ]
        }}
    ]
}}

RULES:
- Generate 1-3 targeted questions (only what's needed)
- Each question has 3-6 options (A-C to A-F)
- DO NOT include "Custom" or "Other" as an option
- Options should be specific to the product/context

Return ONLY valid JSON."""

# =============================================================================
# QWEN VL PROMPTS (Vision model - keep concise)
# =============================================================================

PRODUCT_DETAILS_EXTRACTION_PROMPT = """Analyze this product image for preservation.

Return JSON:
{{
    "product_type": "type of product",
    "product_colors": ["list of colors"],
    "product_materials": ["list of materials"],
    "product_labels": ["visible text/logos"],
    "product_shape": "shape description",
    "preservation_notes": "critical details to preserve"
}}

Be specific and accurate."""

REFERENCE_STYLE_EXTRACTION_PROMPT = """Extract style parameters from this reference image.

Return JSON:
{{
    "scene": "environment description",
    "lighting_type": "lighting type",
    "style_category": "visual style",
    "camera_angle": "camera perspective",
    "mood": "emotional atmosphere",
    "color_palette": "color scheme",
    "background_detail": "background complexity"
}}

Be specific about what can be applied to product photography."""

# =============================================================================
# TEXT OVERLAY PROMPTS
# =============================================================================

TEXT_COORDINATES_PROMPT = """Generate text placement for this image.

Text to add: "{text_content}"
User preferences: {text_preferences}

Return JSON:
{{
    "text_elements": [{{
        "text": "the text",
        "position": {{"x": 0.5, "y": 0.1}},
        "style": {{"font_size": 48, "color": "#FFFFFF", "font_weight": "bold"}}
    }}],
    "safe_zones": ["top", "bottom"],
    "avoid_zones": ["center"]
}}

Position x,y are normalized (0-1). Avoid placing text over the product."""

DYNAMIC_TEXT_QUESTIONS_PROMPT = """Generate text style questions based on this image.

Context: {product_context}

Return JSON:
{{
    "questions": [
        {{"id": "t1", "category": "text_content", "question": "What text?", "options": ["A. Product name", "B. Tagline", "C. Price", "D. Custom"]}},
        {{"id": "t2", "category": "text_style", "question": "Text style?", "options": ["A. Modern", "B. Neon", "C. Graffiti", "D. Elegant"]}},
        {{"id": "t3", "category": "text_position", "question": "Position?", "options": ["A. Top", "B. Bottom", "C. Side"]}}
    ],
    "image_analysis": {{
        "dominant_colors": ["#hex1", "#hex2"],
        "safe_text_zones": ["top", "bottom"]
    }}
}}"""

WANTS_TEXT_PARSE_PROMPT = """Parse user's text decision.

User answer: "{answer}"
Question was: "Do you want to add text?" Options: A. Yes, B. No

Return JSON: {{"wants_text": true/false, "reasoning": "brief reason"}}"""

# =============================================================================
# CREATIVE MODE (for non-strict preservation)
# =============================================================================

CREATIVE_MODE_RULES = """CREATIVE MODE:
- Subtle artistic modifications allowed
- Maintain product recognizability
- Creative color grading permitted
- Still preserve text/labels on product"""
