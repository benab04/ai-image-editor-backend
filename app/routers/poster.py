import base64
import json
import logging
from typing import Optional, Any
from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Body

from app.models.poster import GenerateResponse, ConversationResponse, AnswerRequest, TextAnswerRequest, ImageWithTextQuestionResponse, TextCoordinatesResponse
from app.poster.pipeline.pipeline import run_pipeline_until_questions, process_answers_and_continue
from app.poster.modules.session_manager import get_session, update_session
from app.poster.modules.text_overlay_handler import (
    get_text_question,
    get_text_detail_questions,
    generate_dynamic_text_questions,
    wants_text,
    parse_text_preferences,
    extract_text_content,
    generate_text_coordinates
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["generation"])

router = APIRouter(
    prefix="/api/v1/poster",
    tags=["Poster"],
    responses={404: {"description": "Not found"}},
)

@router.post("/generate", response_model=GenerateResponse)
async def generate_image(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    reference_image: Optional[Any] = File(default=None)
):
    """
    Step 1: Upload image and get MCQ preference questions.
    
    **Parameters:**
    - `file`: Product image (required)
    - `prompt`: Description of what you want (required)
    - `reference_image`: Optional reference image for style extraction (optional)
    
    **Returns:** Session ID and MCQ questions for style preferences
    """
    print("=" * 80)
    print("🔥 API: /generate (Step 1)")
    print("=" * 80)
    
    try:
        print(f"📁 File: {file.filename}")
        
        if not prompt or not prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt is required")
        
        prompt = prompt.strip()
        
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Empty file")
        
        image_base64 = base64.b64encode(image_data).decode("utf-8")
        
        # Handle reference_image - normalize None/empty string cases
        # FastAPI may pass empty string if field is present but empty in form data
        reference_image_upload: Optional[UploadFile] = None
        if reference_image is not None:
            # If it's a string (empty string from form), treat as None
            if isinstance(reference_image, str):
                reference_image_upload = None
            # If it's an UploadFile, use it
            elif isinstance(reference_image, UploadFile):
                # Check if it has a valid filename (not empty)
                if hasattr(reference_image, 'filename') and reference_image.filename:
                    reference_image_upload = reference_image
                else:
                    reference_image_upload = None
            else:
                reference_image_upload = None
        
        reference_image_base64 = ""
        if reference_image_upload is not None:
            try:
                if hasattr(reference_image_upload, 'content_type') and reference_image_upload.content_type:
                    if reference_image_upload.content_type.startswith("image/"):
                        ref_image_data = await reference_image_upload.read()
                        if ref_image_data:
                            reference_image_base64 = base64.b64encode(ref_image_data).decode("utf-8")
                            print("  ✓ Reference image received for style extraction")
            except Exception as e:
                logger.warning(f"Error processing reference image: {e}")
        
        print(f"📊 Prompt: {prompt[:80]}...")
        
        # CHANGED: Removed asyncio.to_thread, added await
        session_id, workflow_type, questions_json = await run_pipeline_until_questions(
            image_base64, 
            prompt, 
            reference_image_base64
        )
        
        if not session_id or not questions_json:
            raise HTTPException(status_code=500, detail="Failed to generate questions")
        
        # Verify session was created and can be retrieved immediately
        from app.poster.modules.session_manager import get_session as verify_session, list_all_sessions
        test_session = verify_session(session_id)
        if not test_session:
            all_sessions = list_all_sessions()
            logger.error(f"CRITICAL: Session {session_id} was created but cannot be retrieved immediately!")
            logger.error(f"All sessions in memory: {all_sessions}")
            raise HTTPException(status_code=500, detail=f"Session creation failed - session not found after creation. Created ID: {session_id}, Available: {all_sessions}")
        
        logger.info(f"✓ Verified session {session_id} exists and is retrievable")
        print(f"✓ Verified session {session_id} exists")
        
        questions = json.loads(questions_json)
        
        print(f"\n✅ Generated {len(questions)} questions")
        print(f"✅ Session: {session_id}")
        
        return GenerateResponse(
            session_id=session_id,
            questions=questions,
            message="Please answer the preference questions"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate/answers", response_model=ImageWithTextQuestionResponse)
async def submit_answers(request: AnswerRequest = Body(...)):
    """
    Step 2: Submit answers to MCQ questions (Style decision).
    
    Returns generated image + question about adding text.
    """
    print("=" * 80)
    print("🔥 API: /generate/answers (Step 2)")
    print("=" * 80)
    
    try:
        session_id = request.session_id
        user_answer = request.answer
        
        if not session_id:
            raise HTTPException(status_code=400, detail="session_id required")
        
        if not user_answer:
            raise HTTPException(status_code=400, detail="answer required")
        
        # Log session lookup attempt
        logger.info(f"Looking up session: {session_id}")
        print(f"🔍 Looking up session: {session_id}")
        
        session_state = get_session(session_id)
        if not session_state:
            # Log all available sessions for debugging
            try:
                from app.poster.modules.session_manager import _sessions
                available_sessions = list(_sessions.keys()) if hasattr(_sessions, 'keys') else []
                logger.error(f"Session {session_id} not found. Available sessions: {available_sessions}")
                print(f"❌ Session {session_id} not found!")
                print(f"   Available sessions: {available_sessions}")
            except Exception as debug_error:
                logger.error(f"Error getting session list: {debug_error}")
            
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        
        current_round = session_state.get("mcq_retry_count", 0)
        print(f"📊 Session: {session_id} (Round {current_round + 1}/2)")
        
        # Process answers (handles logic internally via graph)
        # CHANGED: Removed asyncio.to_thread, added await
        needs_more, result, workflow_type = await process_answers_and_continue(
            session_id,
            user_answer
        )
        
        if needs_more:
            # More style questions needed
            questions = json.loads(result) if isinstance(result, str) else result
            print(f"📋 Follow-up needed - {len(questions)} questions")
            
            return ImageWithTextQuestionResponse(
                stage="style_questions",
                image_base64="",
                text_question=None,
                follow_up_questions=questions,
                message="Please answer follow-up questions"
            )
        else:
            # Image generated - now ask about text
            print("✅ Image generated! Asking about text...")
            
            # Store image in session for text flow
            update_session(session_id, {
                "generated_image": result,
                "stage": "text_question"
            })
            
            text_question = get_text_question()[0]
            
            return ImageWithTextQuestionResponse(
                stage="text_question",
                image_base64=result,
                text_question=text_question,
                follow_up_questions=[],
                message="Image generated! Do you want to add text overlay?"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate/text", response_model=ConversationResponse)
async def handle_text_decision(request: TextAnswerRequest = Body(...)):
    """
    Step 3: Handle user's decision about adding text.
    
    If yes: Returns text detail questions
    If no: Returns final image and cleanup
    """
    print("=" * 80)
    print("🔥 API: /generate/text (Step 3)")
    print("=" * 80)
    
    try:
        session_id = request.session_id
        answer = request.answer
        
        session_state = get_session(session_id)
        if not session_state:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        
        # Try both field names for backward compatibility
        generated_image = session_state.get("generated_image", "") or session_state.get("image_base64_step1", "")
        if not generated_image:
            raise HTTPException(status_code=400, detail="No generated image found in session")
        
        if await wants_text(answer):
            # User wants text - generate dynamic questions based on the image
            print("📝 User wants text - generating dynamic text questions...")
            
            # Get product context from session
            product_context = session_state.get("user_prompt", "")
            
            # Generate dynamic questions based on image analysis
            # CHANGED: Removed asyncio.to_thread, added await
            text_questions = await generate_dynamic_text_questions(
                generated_image,
                product_context
            )
            
            update_session(session_id, {"stage": "text_details"})
            
            return ConversationResponse(
                needs_more_info=True,
                questions=text_questions,
                image_base64=generated_image,
                message="Please answer the text preference questions"
            )
        else:
            # User doesn't want text - return final image
            print("✅ No text requested - returning final image")
            
            from app.poster.modules.session_manager import delete_session
            delete_session(session_id)
            
            return ConversationResponse(
                needs_more_info=False,
                questions=[],
                image_base64=generated_image,
                message="Image generation complete!"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate/text/apply", response_model=TextCoordinatesResponse)
async def apply_text(request: TextAnswerRequest = Body(...)):
    """
    Step 4: Generate text coordinates based on user preferences.
    
    Returns image + text overlay JSON with coordinates.
    """
    print("=" * 80)
    print("🔥 API: /generate/text/apply (Step 4)")
    print("=" * 80)
    
    try:
        session_id = request.session_id
        answer = request.answer
        custom_text = request.custom_text
        
        session_state = get_session(session_id)
        if not session_state:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        
        # Try both field names for backward compatibility
        generated_image = session_state.get("generated_image", "") or session_state.get("image_base64_step1", "")
        if not generated_image:
            raise HTTPException(status_code=400, detail="No generated image found")
        
        # Parse text preferences
        text_questions = get_text_detail_questions()
        preferences = parse_text_preferences(answer, text_questions)
        
        # Get text content
        if custom_text:
            text_content = custom_text
        else:
            text_content = extract_text_content(preferences, answer)
        
        print(f"📝 Text content: {text_content}")
        print(f"📝 Preferences: {preferences}")
        
        # Generate coordinates with Gemini
        # CHANGED: Removed asyncio.to_thread, added await
        text_data = await generate_text_coordinates(
            generated_image,
            text_content,
            preferences
        )
        
        # Check if there was an error
        if text_data.get("error"):
            print(f"⚠️ Text coordinates generated with fallback (error: {text_data.get('error')})")
        else:
            print("✅ Text coordinates generated successfully!")
        
        # Clean up session
        from app.poster.modules.session_manager import delete_session
        delete_session(session_id)
        
        return TextCoordinatesResponse(
            image_base64=generated_image,
            text_overlay=text_data,
            message="Text overlay data generated successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Request failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))