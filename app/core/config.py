"""
Core configuration for the FastAPI application
"""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Application settings"""
    
    # API Configuration
    APP_NAME: str = "Style Transfer API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "API for image style transfer using image references or text prompts"
    
    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8001
    
    # CORS Configuration  
    ALLOWED_ORIGINS: list = ["*"]
    
    # Upload Configuration
    UPLOAD_FOLDER: str = "uploads"
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB
    
    # External API Configuration
    # FLUX_API_URL: str = "https://vjsreekar--flux-kontext-inference-web-infer.modal.run/"
    FLUX_API_TIMEOUT: int = 120
    
    # Model Configuration
    QWEN_MODEL_NAME: str = "Qwen/Qwen2.5-0.5B-Instruct"
    BLIP_MODEL_NAME: str = "Salesforce/blip-image-captioning-large"
    CLIP_MODEL_NAME: str = "ViT-L-14/openai"
    
    # --- DYNAMIC URLS (Loaded from .env) ---
    # We define the types here. Pydantic will auto-fill these from the .env file.
    # If the .env file is missing, it will use these strings as default fallbacks.
    SAM3_URL: str = "/segment"
    FLUX_URL: str = "/generate"
    LAMA_URL: str = "/inpaint"
    LAMA_CHAT_URL: str= "/generate"
    CUSTOM_MODEL_URL: str = "/"
    QWEN_VL_URL: str = "/generate"
    QWEN_SIMPLE_API_URL: str = "/generate"
    CSRNET_URL: str="/enhance"
    
    # S2 Image Pipeline API URLs
    QWEN3VL_API_URL: str = "https://rohankumarpandey234--qwen-vl-h100-prod-fastapi-app.modal.run"
    QWEN3VL_API_ENDPOINT: str = "/generate-upload"
    QWEN3VL_TIMEOUT: int = 60
    # FLUX_URL is loaded from .env (same as other services)

    # AI Suggestions Configuration
    AI_SUGGESTIONS_ENABLED: bool = True
    AI_QWEN_MODEL_PATH: str = "Qwen/Qwen2.5-3B-Instruct"
    AI_BLIP_MODEL_PATH: str = "Salesforce/blip-image-captioning-large"

    # AI Model Settings
    AI_SUGGESTION_TIMEOUT: int = 300  # 5 minutes
    AI_MAX_IMAGE_SIZE: int = 4096  # Max dimension
    AI_MAX_FILE_SIZE_BYTES: int = 10*1024*1024 #10mb
    AI_SUPPORTED_FORMATS: list = [".jpg", ".jpeg", ".png", ".webp"]

    AI_BLIP_MAX_NEW_TOKENS: int = 50
    AI_QWEN_MAX_NEW_TOKENS: int = 1024
    AI_QWEN_TEXT_MAX_NEW_TOKENS: int = 256  # Increased from 150 for better prompts
    AI_QWEN_TEXT_TEMPERATURE: float = 0.7  # Changed from 0.45 for more creativity
    AI_QWEN_TEXT_TOP_P: float = 0.9
    

    # Flux Generation Parameters
    AI_FLUX_TIMEOUT: int = 300
    AI_FLUX_NUM_INFERENCE_STEPS: int = 28  # Better quality than 15
    AI_FLUX_GUIDANCE_SCALE: float = 3.5
    AI_FLUX_SEED: int = 42

    # Pipeline Parameters
    AI_NUM_CREATIVE_SUGGESTIONS: int = 4

    # Configuration for Pydantic V2
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",  # Prevents crashes if .env has extra variables
        case_sensitive=True
    )

# Initialize settings
settings = Settings()

# Create upload folder if it doesn't exist
os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)