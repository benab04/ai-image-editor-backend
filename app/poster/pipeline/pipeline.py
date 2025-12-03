import base64
import json
import logging
from typing import Tuple, Dict, Any, Union

from app.poster.pipeline.state import PipelineState
from app.poster.pipeline.graph import get_graph
from app.poster.modules.session_manager import create_session, get_session, update_session, delete_session
from app.poster.modules.planner import process_user_answers

logger = logging.getLogger(__name__)


def _create_initial_state(
    image_base64: str, 
    user_prompt: str, 
    reference_image_base64: str = ""
) -> PipelineState:
    """Create initial pipeline state."""
    return {
        "image_base64_input": image_base64,
        "user_prompt": user_prompt,
        "reference_image_base64": reference_image_base64,
        "workflow_type": "STANDARD",
        "session_id": "",
        "awaiting_style_answers": False,
        "mcq_retry_count": 0,
        "extracted_params": "",
        "style_questions": "",
        "style_answers": "",
        "user_preferences": "",
        "conversation_history": "",
        "step1_template": "",
        "prompt_step1": "",
        "image_base64_step1": ""
    }


# CHANGED: Added 'async'
async def run_pipeline_until_questions(
    image_base64: str, 
    user_prompt: str, 
    reference_image_base64: str = ""
) -> Tuple[str, str, str]:
    """
    Run pipeline until questions are generated (ASYNC).
    """
    try:
        logger.info("=" * 60)
        logger.info("Running Pipeline - Initial Questions")
        logger.info("=" * 60)
        
        initial_state = _create_initial_state(image_base64, user_prompt, reference_image_base64)
        
        graph = get_graph()
        
        # CHANGED: Use await graph.ainvoke()
        final_state = await graph.ainvoke(initial_state)
        
        workflow_type = final_state.get("workflow_type", "STANDARD")
        awaiting = final_state.get("awaiting_style_answers", False)
        questions_json = final_state.get("style_questions", "")
        
        if awaiting and questions_json:
            # Create session and set session_id in the state
            # Note: create_session/update_session are synchronous memory ops, so no await needed
            session_id = create_session(final_state)
            
            # Update the state with session_id before storing
            final_state["session_id"] = session_id
            # Update session with session_id to ensure it's stored
            update_session(session_id, {"session_id": session_id})
            logger.info(f"Created session: {session_id}")
            return session_id, workflow_type, questions_json
        
        logger.warning("No questions generated")
        return "", workflow_type, ""
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise RuntimeError(f"Pipeline failed: {e}") from e


# CHANGED: Added 'async'
async def process_answers_and_continue(
    session_id: str, 
    user_answer: Union[str, list, dict]
) -> Tuple[bool, str, str]:
    """
    Process user's answer (any format) and continue conversation or generate image (ASYNC).
    """
    try:
        logger.info("Processing user answer...")
        
        state = get_session(session_id)
        if not state:
            raise ValueError(f"Session not found: {session_id}")
        
        # Normalize answer to string for Gemini evaluation
        answer_text = _normalize_answer(user_answer)
        
        # Ensure session_id is set in state
        state["session_id"] = session_id
        
        # Process with Gemini
        # CHANGED: Added await because planner.process_user_answers is now async
        updates = await process_user_answers(state, answer_text)
        
        # Update local state
        for key, value in updates.items():
            state[key] = value
        
        # Ensure session_id is in updates
        updates["session_id"] = session_id
        
        # Update session state - CRITICAL for persistence
        update_success = update_session(session_id, updates)
        if not update_success:
            logger.error(f"Failed to update session {session_id}")
            raise RuntimeError(f"Failed to update session {session_id}")
        
        logger.info(f"✓ Updated session {session_id} with fields: {list(updates.keys())}")
        
        # Check if we need more questions
        if state.get("awaiting_style_answers", False):
            questions = state.get("style_questions", "[]")
            workflow_type = state.get("workflow_type", "STANDARD")
            return True, questions, workflow_type
        
        # We have enough - generate image
        # CHANGED: Added await
        return await _generate_final_image(session_id, state)
        
    except Exception as e:
        logger.error(f"Error processing answers: {e}")
        raise RuntimeError(f"Error processing answers: {e}") from e


def _normalize_answer(user_answer: Union[str, list, dict]) -> str:
    """Convert any answer format to text for Gemini."""
    if isinstance(user_answer, str):
        return user_answer
    
    if isinstance(user_answer, list):
        # List of {"id": "q1", "answer": "..."} format
        parts = []
        for ans in user_answer:
            if isinstance(ans, dict):
                answer = ans.get("answer", str(ans))
                parts.append(answer)
            else:
                parts.append(str(ans))
        return ". ".join(parts)
    
    if isinstance(user_answer, dict):
        # Direct preferences dict
        parts = []
        for key, value in user_answer.items():
            parts.append(f"{key}: {value}")
        return ". ".join(parts)
    
    return str(user_answer)


# CHANGED: Added 'async'
async def _generate_final_image(session_id: str, state: dict) -> Tuple[bool, str, str]:
    """Generate final image after conversation is complete (ASYNC)."""
    try:
        print("\n" + "=" * 80)
        print("📦 GENERATING FINAL IMAGE")
        print("=" * 80)
        
        # Ensure session_id is set in state
        state["session_id"] = session_id
        
        graph = get_graph()
        
        # CHANGED: Use await graph.ainvoke()
        final_state = await graph.ainvoke(state)
        
        result = final_state.get("image_base64_step1", "")
        workflow_type = final_state.get("workflow_type", "STANDARD")
        
        if not result:
            raise RuntimeError("No image generated")
        
        # CRITICAL: Save the final state back to session so it persists
        # This includes the generated image and all updated fields
        session_updates = {
            "image_base64_step1": result,
            "generated_image": result,  # Also store as generated_image for API compatibility
            "workflow_type": workflow_type,
            "prompt_step1": final_state.get("prompt_step1", ""),
            "step1_template": final_state.get("step1_template", ""),
            "awaiting_style_answers": final_state.get("awaiting_style_answers", False),
            "user_preferences": final_state.get("user_preferences", ""),
            "extracted_params": final_state.get("extracted_params", ""),
            "session_id": session_id,
            "stage": "text_question"  # Set stage for text workflow
        }
        
        # Update session with all final state data
        update_session(session_id, session_updates)
        logger.info(f"✓ Saved final state to session {session_id} (image size: {len(result)} chars)")
        print(f"✓ Saved final state to session {session_id}")
        
        # DO NOT delete session here - text questions come next!
        # Session will be deleted after text workflow completes in api/routes/generate.py
        
        print("\n" + "=" * 80)
        print("✅ IMAGE GENERATED SUCCESSFULLY!")
        print(f"✅ Size: {len(result)} chars")
        print("=" * 80 + "\n")
        
        return False, result, workflow_type
        
    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        # Don't delete session on error either - let the API layer handle cleanup
        raise


# CHANGED: Added 'async'
async def run_pipeline_from_session(session_id: str, style_answers: list) -> Tuple[str, str]:
    """
    Legacy function - continue pipeline with MCQ-style answers (ASYNC).
    """
    # CHANGED: Added await
    needs_more, result, workflow_type = await process_answers_and_continue(session_id, style_answers)
    
    if needs_more:
        raise RuntimeError("More questions needed - use process_answers_and_continue instead")
    
    return result, workflow_type


# CHANGED: Added 'async'
async def run_pipeline_from_base64(
    image_base64: str, 
    user_prompt: str, 
    reference_image_base64: str = ""
) -> Tuple[str, str]:
    """Run full pipeline with default preferences (ASYNC)."""
    try:
        logger.info("Running full pipeline with defaults...")
        
        initial_state = _create_initial_state(image_base64, user_prompt, reference_image_base64)
        
        # Set default preferences to skip questions
        initial_state["user_preferences"] = json.dumps({
            "scene": "Professional studio",
            "camera_angle": "Eye-level",
            "lighting": "Soft studio lighting",
            "style": "Clean, minimalist",
            "_has_enough_info": True
        })
        
        graph = get_graph()
        
        # CHANGED: Use await graph.ainvoke()
        final_state = await graph.ainvoke(initial_state)
        
        result = final_state.get("image_base64_step1", "")
        workflow_type = final_state.get("workflow_type", "STANDARD")
        
        if not result:
            raise RuntimeError("No image generated")
        
        return result, workflow_type
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise RuntimeError(f"Pipeline failed: {e}") from e


# CHANGED: Added 'async'
async def run_pipeline(
    input_image_path: str, 
    user_prompt: str, 
    reference_image_path: str = ""
) -> Tuple[str, str]:
    """Run pipeline from file paths (ASYNC)."""
    try:
        with open(input_image_path, "rb") as f:
            image_data = f.read()
        image_base64 = base64.b64encode(image_data).decode("utf-8")
        
        reference_image_base64 = ""
        if reference_image_path:
            with open(reference_image_path, "rb") as f:
                ref_image_data = f.read()
            reference_image_base64 = base64.b64encode(ref_image_data).decode("utf-8")
        
        # CHANGED: Added await
        return await run_pipeline_from_base64(image_base64, user_prompt, reference_image_base64)
        
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Image not found: {input_image_path}") from e
    except Exception as e:
        raise RuntimeError(f"Pipeline failed: {e}") from e