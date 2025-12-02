import os, socket
print(f"[PIPELINE IMPORT] host={socket.gethostname()} pid={os.getpid()} using session_manager from {__file__}")
import base64
import json
import logging
from typing import Tuple, Dict, Any, Union

from app.poster.pipeline.state import PipelineState
from app.poster.pipeline.graph import get_graph
from app.poster.modules.session_manager import create_session, get_session, update_session, delete_session
from app.poster.modules.planner import process_user_answers

logger = logging.getLogger(__name__)

from app.poster.modules import session_manager as sm
print(f"[PIPELINE] create_session using SessionManager impl at: {sm.__file__}")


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


def run_pipeline_until_questions(
    image_base64: str,
    user_prompt: str,
    reference_image_base64: str = ""
) -> Tuple[str, str, str]:
    """Run pipeline until questions are generated."""
    try:
        logger.info("Running Pipeline - Initial Questions")

        initial_state = _create_initial_state(image_base64, user_prompt, reference_image_base64)

        graph = get_graph()
        final_state = graph.invoke(initial_state)

        workflow_type = final_state.get("workflow_type", "STANDARD")
        awaiting = final_state.get("awaiting_style_answers", False)
        questions_json = final_state.get("style_questions", "")

        if awaiting and questions_json:
            session_id = create_session(final_state)
            final_state["session_id"] = session_id
            update_session(session_id, {"session_id": session_id})
            logger.info(f"Created session: {session_id}")
            return session_id, workflow_type, questions_json

        logger.warning("No questions generated")
        return "", workflow_type, ""

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise RuntimeError(f"Pipeline failed: {e}") from e


def process_answers_and_continue(
    session_id: str,
    user_answer: Union[str, list, dict]
) -> Tuple[bool, str, str]:
    """Process user's answer and continue conversation or generate image."""
    try:
        logger.info("Processing user answer...")

        state = get_session(session_id)
        if not state:
            raise ValueError(f"Session not found: {session_id}")

        answer_text = _normalize_answer(user_answer)
        state["session_id"] = session_id

        updates = process_user_answers(state, answer_text)

        for key, value in updates.items():
            state[key] = value

        updates["session_id"] = session_id
        update_success = update_session(session_id, updates)
        if not update_success:
            raise RuntimeError(f"Failed to update session {session_id}")

        logger.info(f"✓ Updated session {session_id}")

        if state.get("awaiting_style_answers", False):
            questions = state.get("style_questions", "[]")
            workflow_type = state.get("workflow_type", "STANDARD")
            return True, questions, workflow_type

        return _generate_final_image(session_id, state)

    except Exception as e:
        logger.error(f"Error processing answers: {e}")
        raise RuntimeError(f"Error processing answers: {e}") from e


def _normalize_answer(user_answer: Union[str, list, dict]) -> str:
    if isinstance(user_answer, str): return user_answer
    if isinstance(user_answer, list):
        parts = []
        for ans in user_answer:
            parts.append(ans.get("answer", str(ans)) if isinstance(ans, dict) else str(ans))
        return ". ".join(parts)
    if isinstance(user_answer, dict):
        return ". ".join([f"{k}: {v}" for k, v in user_answer.items()])
    return str(user_answer)


def _generate_final_image(session_id: str, state: dict) -> Tuple[bool, str, str]:
    """
    Generate final image.
    
    Behavior:
    1. DB: Stores FILE_REF path (to keep DB small).
    2. Return: Returns actual BASE64 string (for Frontend display).
    """
    try:
        print("\n" + "=" * 80)
        print("📦 GENERATING FINAL IMAGE")
        print("=" * 80)

        state["session_id"] = session_id
        graph = get_graph()
        final_state = graph.invoke(state)
        workflow_type = final_state.get("workflow_type", "STANDARD")
        
        # Path definition
        image_store_dir = "/data/image_store"
        os.makedirs(image_store_dir, exist_ok=True)
        file_id = f"{session_id}_step1"
        file_path = os.path.join(image_store_dir, f"{file_id}.bin")

        final_base64_for_response = ""
        generated_image_path_for_db = ""

        # Logic: Ensure file is on disk for DB, and loaded in memory for Response
        if os.path.exists(file_path):
            # Case A: Node saved to disk. Read it for the API response.
            print(f"✅ Found pre-saved image at {file_path}")
            with open(file_path, "rb") as image_file:
                final_base64_for_response = base64.b64encode(image_file.read()).decode('utf-8')
            generated_image_path_for_db = f"FILE_REF:{file_path}"
            
        else:
            # Case B: Node returned Base64. Write to disk for DB.
            result_base64 = final_state.get("image_base64_step1", "")
            if result_base64:
                final_base64_for_response = result_base64
                with open(file_path, "wb") as f:
                    f.write(base64.b64decode(result_base64))
                generated_image_path_for_db = f"FILE_REF:{file_path}"
            else:
                raise RuntimeError("No image generated (File not on disk AND base64 missing)")

        # Save to Session: Store PATH, clear base64 to save space
        session_updates = {
            "generated_image_path": generated_image_path_for_db, # Store FILE_REF
            "image_base64_step1": "", # Clear big blob from DB state
            "workflow_type": workflow_type,
            "prompt_step1": final_state.get("prompt_step1", ""),
            "step1_template": final_state.get("step1_template", ""),
            "awaiting_style_answers": final_state.get("awaiting_style_answers", False),
            "user_preferences": final_state.get("user_preferences", ""),
            "extracted_params": final_state.get("extracted_params", ""),
            "session_id": session_id,
            "stage": "text_question"
        }

        update_session(session_id, session_updates)
        print(f"✓ Saved final state to session {session_id} (using path ref)")

        print("\n" + "=" * 80)
        print("✅ IMAGE GENERATED SUCCESSFULLY!")
        print(f"✅ DB Path: {generated_image_path_for_db}")
        print("=" * 80 + "\n")

        # Return the BASE64 string to the API, so the user sees the image
        return False, final_base64_for_response, workflow_type

    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        raise


def run_pipeline_from_base64(image_base64: str, user_prompt: str, reference_image_base64: str = "") -> Tuple[str, str]:
    # (Kept as is, assuming one-shot logic is similar)
    try:
        logger.info("Running full pipeline with defaults...")
        initial_state = _create_initial_state(image_base64, user_prompt, reference_image_base64)
        initial_state["user_preferences"] = json.dumps({"_has_enough_info": True})

        graph = get_graph()
        final_state = graph.invoke(initial_state)
        result_base64 = final_state.get("image_base64_step1", "")
        workflow_type = final_state.get("workflow_type", "STANDARD")

        if not result_base64:
             raise RuntimeError("No image generated")
        
        # Write to disk just in case, but return base64
        image_store_dir = "/data/image_store"
        os.makedirs(image_store_dir, exist_ok=True)
        file_path = os.path.join(image_store_dir, "oneshot.bin")
        with open(file_path, "wb") as f:
            f.write(base64.b64decode(result_base64))

        return result_base64, workflow_type # Returning Base64 directly

    except Exception as e:
        raise RuntimeError(f"Pipeline failed: {e}") from e

def run_pipeline(input_image_path: str, user_prompt: str, reference_image_path: str = "") -> Tuple[str, str]:
    try:
        with open(input_image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        reference_image_base64 = ""
        if reference_image_path:
            with open(reference_image_path, "rb") as f:
                reference_image_base64 = base64.b64encode(f.read()).decode("utf-8")
        return run_pipeline_from_base64(image_base64, user_prompt, reference_image_base64)
    except Exception as e:
        raise RuntimeError(f"Pipeline failed: {e}") from e