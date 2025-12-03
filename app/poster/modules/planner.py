import json
import logging
import asyncio
from typing import Dict, Any, Optional

from app.poster.pipeline.state import PipelineState
from app.poster.modules.query_extraction import (
    extract_query_parameters,
    extract_text_parameters,
    extract_product_details,
    get_missing_tier1_params
)
from app.poster.modules.style_extraction import extract_style_from_reference
from app.poster.modules.conversation_handler import (
    generate_initial_mcqs,
    evaluate_user_answer,
    generate_follow_up_mcqs,
    merge_preferences,
    get_structured_preferences,
    MAX_QUESTION_ROUNDS
)

logger = logging.getLogger(__name__)

# CHANGED: Removed ThreadPoolExecutor. 
# We rely on the Event Loop and httpx for parallelism now.

async def planner_node_async(state: PipelineState) -> Dict[str, Any]:
    """
    Async planner node with parallel extraction agents:
    Agent 1: Extract parameters from user's text query (LLM)
    Agent 2: Analyze product image for details (Qwen VL)
    Agent 3: Extract style from reference image (optional)
    
    All agents run in parallel using asyncio.gather.
    """
    try:
        print("\n" + "🧠 " + "=" * 76)
        print("🧠 PLANNER - Parallel Agent Extraction & Priority Check")
        print("🧠 " + "=" * 76)
        logger.info("=== Planner Node (Parallel) ===")
        
        # Check if we have enough info to proceed
        user_preferences = state.get("user_preferences", "")
        if user_preferences:
            try:
                prefs = json.loads(user_preferences)
                if prefs.get("_ready_to_generate"):
                    print("🧠 ✓ Ready to generate - skipping questions\n")
                    return {"awaiting_style_answers": False}
            except:
                pass
        
        # Get inputs
        user_prompt = state.get("user_prompt", "")
        image_base64 = state.get("image_base64_input", "")
        reference_image = state.get("reference_image_base64", "")
        
        # Run extraction agents in parallel using asyncio
        print("🧠 Launching parallel extraction agents...")
        
        # CHANGED: Replaced Executor with direct coroutine calls
        tasks = []
        agent_names = []
        
        # Agent 1: Text parameter extraction (always runs)
        print("  🔤 Agent 1: Text parameter extraction starting...")
        # Note: extract_text_parameters must be 'async def'
        tasks.append(extract_text_parameters(user_prompt))
        agent_names.append("text_params")
        
        # Agent 2: Product image analysis (runs if image provided)
        if image_base64:
            print("  🖼️  Agent 2: Product image analysis starting...")
            # Note: extract_product_details must be 'async def'
            tasks.append(extract_product_details(image_base64))
            agent_names.append("product_details")
        
        # Agent 3: Reference style extraction (runs if reference image provided)
        if reference_image:
            print("  🎨 Agent 3: Reference style extraction starting...")
            # Note: extract_style_from_reference must be 'async def'
            tasks.append(extract_style_from_reference(reference_image))
            agent_names.append("style_params")
        
        # Wait for all agents to complete
        print(f"🧠 Waiting for {len(tasks)} agent(s) to complete...")
        # CHANGED: Use asyncio.gather directly on the coroutines
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        extracted_params = {}
        product_details = {}
        style_params = {}
        
        for i, (name, result) in enumerate(zip(agent_names, results)):
            if isinstance(result, Exception):
                logger.error(f"Agent {name} failed: {result}")
                print(f"  ⚠️ Agent {i+1} ({name}) failed: {result}")
                continue
                
            if name == "text_params":
                extracted_params = result or {}
                print(f"  ✓ Agent 1 completed: {len({k: v for k, v in extracted_params.items() if v})} text parameters")
            elif name == "product_details":
                product_details = result or {}
                print(f"  ✓ Agent 2 completed: {len(product_details)} product details")
            elif name == "style_params":
                style_params = result or {}
                print(f"  ✓ Agent 3 completed: {len(style_params)} style parameters")
        
        # Merge all results
        print("🧠 Merging results from all agents...")
        
        # Add product details if extracted
        if product_details:
            print("🧠 ✓ Product details extracted for preservation")
        
        # Merge style params into extracted
        if style_params:
            print("🧠 ✓ Merging extracted style parameters")
            extracted_params.update(style_params)
        
        # Log extracted
        non_empty = {k: v for k, v in extracted_params.items() if v}
        if non_empty:
            print(f"🧠 ✓ Extracted from query (HIGHEST PRIORITY):")
            for key, value in non_empty.items():
                print(f"   📌 {key}: {value}")
        else:
            print("🧠 No specific parameters found in query")
        
        # Check what TIER-1 params are missing
        missing_tier1 = get_missing_tier1_params(extracted_params)
        
        if missing_tier1:
            print(f"🧠 Missing TIER-1 params: {missing_tier1}")
        else:
            print("🧠 ✓ All TIER-1 params specified by user")
        
        # Generate MCQ questions for missing params (sequential - needs merged params)
        print("🧠 Generating preference questions...")
        
        # CHANGED: Added await
        questions = await generate_initial_mcqs(
            user_prompt=user_prompt,
            extracted_params=extracted_params,
            image_base64=image_base64
        )
        
        print(f"🧠 ✓ Generated {len(questions)} MCQ questions")
        for q in questions:
            priority = q.get("priority", "MEDIUM")
            print(f"   • {q.get('category', 'unknown')}: [{priority}]")
        print()
        
        result = {
            "style_questions": json.dumps(questions),
            "extracted_params": json.dumps(extracted_params),
            "awaiting_style_answers": True,
            "mcq_retry_count": 0
        }
        
        # Store product details if extracted
        if product_details:
            result["_product_details"] = product_details
        
        return result
        
    except Exception as e:
        logger.error(f"Error in planner_node_async: {e}")
        print(f"🧠 ❌ Error: {e}\n")
        # Return default questions on error
        return {
            "style_questions": json.dumps(_get_fallback_mcqs()),
            "awaiting_style_answers": True,
            "mcq_retry_count": 0
        }


def planner_node(state: PipelineState) -> Dict[str, Any]:
    """
    Sync wrapper for the async planner node.
    """
    try:
        # Check if we're already in an event loop
        try:
            loop = asyncio.get_running_loop()
            # If we're in a running loop, we create a task (though this wrapper shouldn't technically be called in async context)
            # This is a compatibility layer.
            if loop.is_running():
                 # Use a thread executor only to bridge sync -> async if absolutely necessary
                 # But ideally, the pipeline should call planner_node_async directly.
                 import concurrent.futures
                 with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, planner_node_async(state))
                    return future.result()
        except RuntimeError:
            return asyncio.run(planner_node_async(state))
            
    except Exception as e:
        logger.error(f"Error in planner_node sync wrapper: {e}")
        print(f"🧠 ❌ Error in sync wrapper: {e}\n")
        # Fall back to sequential execution
        return asyncio.run(_planner_node_sequential_async(state))


# CHANGED: Made the fallback async as well, as dependencies are now async
async def _planner_node_sequential_async(state: PipelineState) -> Dict[str, Any]:
    """
    Fallback sequential planner node (used if parallel fails).
    """
    try:
        print("\n" + "🧠 " + "=" * 76)
        print("🧠 PLANNER - Sequential Extraction (Fallback)")
        print("🧠 " + "=" * 76)
        logger.info("=== Planner Node (Sequential Fallback) ===")
        
        # Check if we have enough info to proceed
        user_preferences = state.get("user_preferences", "")
        if user_preferences:
            try:
                prefs = json.loads(user_preferences)
                if prefs.get("_ready_to_generate"):
                    print("🧠 ✓ Ready to generate - skipping questions\n")
                    return {"awaiting_style_answers": False}
            except:
                pass
        
        # Get inputs
        user_prompt = state.get("user_prompt", "")
        image_base64 = state.get("image_base64_input", "")
        
        # Extract parameters sequentially
        print("🧠 Analyzing user query and product image...")
        
        # CHANGED: Added await
        extracted_params = await extract_query_parameters(user_prompt, image_base64)
        
        # Store product details separately if extracted
        product_details = extracted_params.get("_product_details", {})
        if product_details:
            print("🧠 ✓ Product details extracted for preservation")
            del extracted_params["_product_details"]
        
        # Check for reference image and extract style if present
        reference_image = state.get("reference_image_base64", "")
        if reference_image:
            print("🧠 Reference image detected - extracting style...")
            # CHANGED: Added await
            style_params = await extract_style_from_reference(reference_image)
            if style_params:
                print("🧠 ✓ Merging extracted style parameters")
                extracted_params.update(style_params)
        
        # Log extracted
        non_empty = {k: v for k, v in extracted_params.items() if v}
        if non_empty:
            print(f"🧠 ✓ Extracted from query (HIGHEST PRIORITY):")
            for key, value in non_empty.items():
                print(f"   📌 {key}: {value}")
        else:
            print("🧠 No specific parameters found in query")
        
        # Check what TIER-1 params are missing
        missing_tier1 = get_missing_tier1_params(extracted_params)
        
        if missing_tier1:
            print(f"🧠 Missing TIER-1 params: {missing_tier1}")
        else:
            print("🧠 ✓ All TIER-1 params specified by user")
        
        # Generate MCQ questions for missing params
        print("🧠 Generating preference questions...")
        
        # CHANGED: Added await
        questions = await generate_initial_mcqs(
            user_prompt=user_prompt,
            extracted_params=extracted_params,
            image_base64=image_base64
        )
        
        print(f"🧠 ✓ Generated {len(questions)} MCQ questions")
        for q in questions:
            priority = q.get("priority", "MEDIUM")
            print(f"   • {q.get('category', 'unknown')}: [{priority}]")
        print()
        
        result = {
            "style_questions": json.dumps(questions),
            "extracted_params": json.dumps(extracted_params),
            "awaiting_style_answers": True,
            "mcq_retry_count": 0
        }
        
        if product_details:
            result["_product_details"] = product_details
        
        return result
        
    except Exception as e:
        logger.error(f"Error in sequential planner_node: {e}")
        print(f"🧠 ❌ Error: {e}\n")
        return {
            "style_questions": json.dumps(_get_fallback_mcqs()),
            "awaiting_style_answers": True,
            "mcq_retry_count": 0
        }


# CHANGED: Converted to async def
async def process_user_answers(state: dict, user_answer: str) -> Dict[str, Any]:
    """
    Process user's answer (MCQ selection or free-form).
    Uses tier-based priority checking to decide if more questions are needed.
    """
    try:
        logger.info("Processing user answer...")
        print("\n🧠 Processing user answer...")
        
        user_prompt = state.get("user_prompt", "")
        image_base64 = state.get("image_base64_input", "")
        mcq_retry_count = state.get("mcq_retry_count", 0)
        
        # Get extracted params
        extracted_params = {}
        extracted_json = state.get("extracted_params", "")
        if extracted_json:
            try:
                extracted_params = json.loads(extracted_json)
            except:
                pass
        
        # Get current questions
        questions = []
        questions_json = state.get("style_questions", "")
        if questions_json:
            try:
                questions = json.loads(questions_json)
            except:
                pass
        
        # Get existing preferences
        existing_prefs = {}
        prefs_json = state.get("user_preferences", "")
        if prefs_json:
            try:
                existing_prefs = json.loads(prefs_json)
            except:
                pass
        
        # Increment round counter
        current_round = mcq_retry_count + 1
        
        print(f"🧠 Round {current_round}/{MAX_QUESTION_ROUNDS}")
        
        # Evaluate answer with Gemini
        # CHANGED: Added await
        evaluation = await evaluate_user_answer(
            user_prompt=user_prompt,
            user_answer=user_answer,
            extracted_params=extracted_params,
            questions=questions,
            current_round=current_round,
            image_base64=image_base64
        )
        
        # Log what was parsed
        parsed_prefs = evaluation.get("parsed_preferences", {})
        
        user_choices = evaluation.get("user_choices_summary", [])
        if user_choices:
            print(f"🧠 Parsed user choices:")
            for choice in user_choices:
                print(f"   ✓ {choice}")
        
        # Merge preferences with priority
        merged = merge_preferences(extracted_params, {**existing_prefs, **parsed_prefs})
        
        # Check tier-1 status
        tier1_status = evaluation.get("tier1_status", {})
        tier1_complete = all([
            tier1_status.get("scene", False) or extracted_params.get("scene") or merged.get("scene"),
            tier1_status.get("lighting_type", False) or extracted_params.get("lighting_type") or merged.get("lighting_type") or merged.get("lighting"),
            tier1_status.get("style_category", False) or extracted_params.get("style_category") or merged.get("style_category") or merged.get("style"),
            tier1_status.get("camera_angle", False) or extracted_params.get("camera_angle") or merged.get("camera_angle")
        ])
        
        has_enough = evaluation.get("has_enough_info", False) or tier1_complete
        need_follow_up = evaluation.get("need_follow_up", False)
        
        # Check round limit
        if current_round >= MAX_QUESTION_ROUNDS:
            has_enough = True
            need_follow_up = False
            print(f"🧠 Max question rounds ({MAX_QUESTION_ROUNDS}) reached - proceeding with available info")
        
        if has_enough or not need_follow_up:
            # Ready to generate - log what we're using
            print(f"🧠 ✓ Enough information collected - proceeding to generation")
            
            # Get structured preferences for logging
            structured = get_structured_preferences(extracted_params, merged)
            
            if structured.get("user_specified"):
                print(f"🧠 User specified (HIGHEST priority):")
                for k, v in structured["user_specified"].items():
                    display_val = v.get('value', v) if isinstance(v, dict) else v
                    print(f"   📌 {k}: {display_val}")
            
            if structured.get("user_choices"):
                print(f"🧠 User MCQ choices (HIGH priority):")
                for k, v in structured["user_choices"].items():
                    display_val = v.get('value', v) if isinstance(v, dict) else v
                    print(f"   ✓ {k}: {display_val}")
            
            merged["_ready_to_generate"] = True
            print()
            
            return {
                "user_preferences": json.dumps(merged),
                "awaiting_style_answers": False,
                "mcq_retry_count": current_round
            }
        else:
            # Generate follow-up MCQs (max 2-3 questions)
            missing = evaluation.get("missing_critical", [])
            focus = evaluation.get("follow_up_focus", "")
            
            print(f"🧠 Need more info for: {missing}")
            
            # CHANGED: Added await
            follow_ups = await generate_follow_up_mcqs(
                user_prompt=user_prompt,
                current_preferences=merged,
                missing_params=missing,
                focus_area=focus,
                image_base64=image_base64
            )
            
            print(f"🧠 Generated {len(follow_ups)} follow-up questions\n")
            
            return {
                "style_questions": json.dumps(follow_ups),
                "user_preferences": json.dumps(merged),
                "awaiting_style_answers": True,
                "mcq_retry_count": current_round
            }
        
    except Exception as e:
        logger.error(f"Error processing answers: {e}")
        print(f"🧠 ❌ Error: {e} - proceeding with defaults\n")
        # On error, proceed with defaults
        return {
            "awaiting_style_answers": False,
            "user_preferences": json.dumps({"_ready_to_generate": True})
        }

def _get_fallback_mcqs() -> list:
    """Fallback MCQs with priority markers if generation fails."""
    return [
        {
            "id": "q1",
            "category": "scene",
            "priority": "CRITICAL",
            "question": "Q1. Where should the product be photographed?",
            "options": [
                {"key": "A", "value": "Studio", "effect": "professional"},
                {"key": "B", "value": "Lifestyle setting", "effect": "relatable"},
                {"key": "C", "value": "Outdoor", "effect": "natural"},
                {"key": "D", "value": "Minimal surface", "effect": "elegant"},
                {"key": "E", "value": "Abstract background", "effect": "artistic"}
            ]
        },
        {
            "id": "q2",
            "category": "camera_angle",
            "priority": "HIGH",
            "question": "Q2. What camera angle?",
            "options": [
                {"key": "A", "value": "Eye-level", "effect": "direct"},
                {"key": "B", "value": "Slightly elevated", "effect": "natural"},
                {"key": "C", "value": "High angle", "effect": "overview"},
                {"key": "D", "value": "Low angle", "effect": "powerful"},
                {"key": "E", "value": "Overhead", "effect": "graphic"}
            ]
        },
        {
            "id": "q3",
            "category": "lighting_type",
            "priority": "CRITICAL",
            "question": "Q3. What lighting style?",
            "options": [
                {"key": "A", "value": "Soft studio", "effect": "clean"},
                {"key": "B", "value": "Dramatic", "effect": "moody"},
                {"key": "C", "value": "Natural", "effect": "organic"},
                {"key": "D", "value": "Rim/backlit", "effect": "ethereal"},
                {"key": "E", "value": "Bright commercial", "effect": "vibrant"}
            ]
        },
        {
            "id": "q4",
            "category": "style_category",
            "priority": "CRITICAL",
            "question": "Q4. What visual style?",
            "options": [
                {"key": "A", "value": "Minimal", "effect": "clean"},
                {"key": "B", "value": "Luxury", "effect": "premium"},
                {"key": "C", "value": "Editorial", "effect": "artistic"},
                {"key": "D", "value": "Lifestyle", "effect": "authentic"},
                {"key": "E", "value": "Commercial", "effect": "bold"}
            ]
        },
        {
            "id": "q5",
            "category": "color_palette",
            "priority": "HIGH",
            "question": "Q5. What color mood?",
            "options": [
                {"key": "A", "value": "Warm tones", "effect": "cozy"},
                {"key": "B", "value": "Cool tones", "effect": "calm"},
                {"key": "C", "value": "Neutral", "effect": "timeless"},
                {"key": "D", "value": "Vibrant", "effect": "energetic"},
                {"key": "E", "value": "Match product", "effect": "harmonious"}
            ]
        },
        {
            "id": "q6",
            "category": "mood",
            "priority": "HIGH",
            "question": "Q6. What mood/atmosphere?",
            "options": [
                {"key": "A", "value": "Sophisticated", "effect": "refined"},
                {"key": "B", "value": "Dramatic", "effect": "impactful"},
                {"key": "C", "value": "Calm", "effect": "peaceful"},
                {"key": "D", "value": "Energetic", "effect": "dynamic"},
                {"key": "E", "value": "Cozy", "effect": "inviting"}
            ]
        },
        {
            "id": "q7",
            "category": "preservation",
            "priority": "MEDIUM",
            "question": "Q7. Product preservation level?",
            "options": [
                {"key": "A", "value": "Strict - keep exactly as is", "effect": "no modifications"},
                {"key": "B", "value": "Creative - allow modifications", "effect": "enhancements allowed"}
            ]
        }
    ]
