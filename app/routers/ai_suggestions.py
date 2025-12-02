"""
AI Suggestions Router
Exposes the endpoints for Analysis (/suggestions) and Processing (/process).
"""
from fastapi import APIRouter, File, UploadFile, HTTPException, status, Form
from app.models.ai_suggestions import AISuggestionsModel
from app.ai_suggestions.schemas import APIResponse, APIProcessResponse
from app.core.config import settings
import logging

# Initialize Router
router = APIRouter(
    prefix="/api/v1/ai",
    tags=["AI Suggestions"]
)

# Initialize Model (Singleton approach recommended)
ai_model = AISuggestionsModel()

@router.post("/suggestions", response_model=APIResponse)
async def get_suggestions(image: UploadFile = File(...)):
    """
    Upload an image to generate 5 smart enhancement suggestions via Qwen-VL.
    
    Returns a list of suggestions (text) which can then be applied using /process.
    """
    try:
        # 1. Validation
        file_ext = image.filename.split('.')[-1].lower()
        if f".{file_ext}" not in settings.AI_SUPPORTED_FORMATS: # e.g. ['.jpg', '.png', '.webp']
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported format. Allowed: {settings.AI_SUPPORTED_FORMATS}"
            )
            
        # 2. Read File
        content = await image.read()
        
        # Optional: Size check
        if hasattr(settings, 'AI_MAX_FILE_SIZE_BYTES') and len(content) > settings.AI_MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=400, detail="Image file too large.")

        # 3. Process (Analysis)
        result = await ai_model.analyze_image(content)
        
        return APIResponse(
            success=True,
            data=result
        )

    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="AI Service timeout. The image analysis took too long."
        )
    except Exception as e:
        # Log internal errors but return generic message to user unless in debug
        logging.error(f"AI Suggestions Error: {str(e)}")
        return APIResponse(
            success=False,
            error=str(e)
        )


@router.post("/process", response_model=APIProcessResponse)
async def process_suggestion(
    image: UploadFile = File(...),
    enhancement_prompt: str = Form(...),
    rank: int = Form(...)
):
    """
    Apply a specific enhancement suggestion using Flux.
    
    Takes the original image and the specific enhancement prompt (from /suggestions),
    applies guardrails, and returns the modified image.
    """
    try:
        print(f"\n🎨 [AI API] Processing Request - Rank {rank}")

        # 1. Validation
        file_ext = image.filename.split('.')[-1].lower()
        if f".{file_ext}" not in settings.AI_SUPPORTED_FORMATS:
            raise HTTPException(status_code=400, detail="Unsupported format")

        # 2. Read File
        content = await image.read()
        
        # Size check
        if hasattr(settings, 'AI_MAX_FILE_SIZE_BYTES') and len(content) > settings.AI_MAX_FILE_SIZE_BYTES:
             raise HTTPException(status_code=400, detail="Image file too large")

        # 3. Call Model (Execution)
        result = await ai_model.process_enhancement(
            image_content=content,
            prompt=enhancement_prompt,
            rank=rank
        )

        return APIProcessResponse(
            success=True,
            data=result
        )

    except Exception as e:
        logging.error(f"AI Process Error: {str(e)}")
        return APIProcessResponse(
            success=False,
            error=str(e)
        )