from typing import List, Dict, Union, Optional, Any
from pydantic import BaseModel


class GenerateResponse(BaseModel):
    """Response for /generate - returns MCQ questions."""
    session_id: str
    questions: List[Dict]
    message: str = "Answer the MCQ questions to continue"
    hint: str = "Format: '1-A, 2-B, 3-C...' or describe preferences in text"


class AnswerRequest(BaseModel):
    """Request for /generate/answers - accepts flexible answer formats."""
    session_id: str
    answer: Union[str, List[Dict], Dict]
    
    class Config:
        json_schema_extra = {
            "examples": [
                {"session_id": "abc", "answer": "1-A, 2-B, 3-C, 4-A, 5-E, 6-A"},
                {"session_id": "abc", "answer": "Studio with soft lighting, minimal style"}
            ]
        }

class TextAnswerRequest(BaseModel):
    """Request for text-related endpoints."""
    session_id: str
    answer: str
    custom_text: Optional[str] = None
    
    class Config:
        json_schema_extra = {
            "examples": [
                {"session_id": "abc", "answer": "A"},
                {"session_id": "abc", "answer": "T1-A, T2-B, T3-A, T4-B, T5-C", "custom_text": "Premium Quality"}
            ]
        }


class ConversationResponse(BaseModel):
    """Response for follow-up questions or final image."""
    needs_more_info: bool
    questions: List[Dict] = []
    image_base64: str = ""
    workflow_type: str = "STANDARD"
    message: str = ""


class ImageWithTextQuestionResponse(BaseModel):
    stage: str  # "style_questions", "text_question", "complete"
    image_base64: str = ""
    text_question: Optional[Dict] = None
    follow_up_questions: List[Dict] = []
    message: str = ""


class TextElement(BaseModel):
    """Single text element with position and style."""
    text: str
    position: Dict[str, Any]  # {x, y, anchor}
    style: Dict[str, Any]  # {font_family, font_size, color, etc.}
    bounding_box: Optional[Dict[str, int]] = None


class TextOverlayData(BaseModel):
    """Text overlay data with coordinates."""
    text_elements: List[Dict[str, Any]]
    image_analysis: Optional[Dict[str, Any]] = None
    recommendations: Optional[Dict[str, Any]] = None


class TextCoordinatesResponse(BaseModel):
    """Final response with image and text coordinates."""
    image_base64: str
    text_overlay: Dict[str, Any]
    message: str = "Text overlay data generated"
