from typing import TypedDict, Optional, Dict, Any


class PipelineState(TypedDict, total=False):
    # Input
    image_base64_input: str
    user_prompt: str
    reference_image_base64: str
    
    # Workflow control
    workflow_type: str
    session_id: str
    awaiting_style_answers: bool
    mcq_retry_count: int
    
    # Parameter extraction
    extracted_params: str  # JSON - params from user's original query
    _product_details: Dict[str, Any]  # Product details extracted from product image (for preservation)
    
    # Conversation Q&A
    style_questions: str  # JSON - current questions
    style_answers: str  # JSON - raw answers (legacy)
    user_preferences: str  # JSON - merged preferences from all sources
    conversation_history: str  # JSON - full Q&A history
    
    # Prompt generation
    step1_template: str  # Creative prompt
    prompt_step1: str  # Structured JSON for Flux
    
    # Output
    image_base64_step1: str  # Final generated image
