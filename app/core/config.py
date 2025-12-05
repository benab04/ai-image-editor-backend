"""
Core configuration for the Backend application
"""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings"""

    # API Configuration
    APP_NAME: str = "Backend API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "API for the Backend application"

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8001

    # CORS Configuration
    ALLOWED_ORIGINS: list = ["*"]

    # Upload Configuration
    UPLOAD_FOLDER: str = "uploads"
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB


    FLUX_API_TIMEOUT: int = 120


    # --- DYNAMIC URLS (Loaded from .env) ---
    # We define the types here. Pydantic will auto-fill these from the .env file.
    # If the .env file is missing, it will use these strings as default fallbacks.
    SAM3_URL: str = "/segment"
    FLUX_URL: str = "/generate"
    LAMA_URL: str = "/inpaint"
    LAMA_CHAT_URL: str = "/generate"
    CUSTOM_MODEL_URL: str = "/"
    QWEN_VL_URL: str = "/generate"
    QWEN_SIMPLE_API_URL: str = "/generate"
    CSRNET_URL: str = "/enhance"
    KK_URL: str = "/generate"
    FLUX_FILL_URL: str ="/edit"    

    # S2 Image Pipeline API URLs
    QWEN3VL_API_URL: str = "/"
    QWEN3VL_API_ENDPOINT: str = "/generate"
    QWEN3VL_TIMEOUT: int = 150
    # FLUX_URL is loaded from .env (same as other services)




    AI_MAX_FILE_SIZE_BYTES: int = 50*1024*1024  # 50mb
    AI_SUPPORTED_FORMATS: list = [".jpg", ".jpeg", ".png", ".webp"]
    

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
