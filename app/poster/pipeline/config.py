import os
import logging

logger = logging.getLogger(__name__)

# Llama 3.2 3B API URL (for query reformulation - text-only tasks)
CUSTOM_MODEL_URL = os.environ.get("QWEN_SIMPLE_API_URL")

# Qwen VL API URL (for vision tasks - style extraction and text overlay)
QWEN_VL_URL = os.environ.get("QWEN_VL_API_URL")

MODAL_FLUX_URL = os.environ.get("FLUX_URL")

# Log configuration on module load
print(f"🔑 Llama 3.2 3B URL: {CUSTOM_MODEL_URL}")
print(f"🔑 Qwen VL URL: {QWEN_VL_URL}")
logger.info(f"Llama 3.2 3B URL: {CUSTOM_MODEL_URL}")
logger.info(f"Qwen VL URL: {QWEN_VL_URL}")
