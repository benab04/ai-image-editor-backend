import modal


# Define the Modal App
app = modal.App("adobe-unified-backend-lite")


# 1. DEFINE PERSISTENT STORAGE
# This creates/attaches the disk for the Poster Session Manager (SQL + Images)
# It ensures user sessions survive restarts/redeploys.
poster_volume = modal.Volume.from_name("poster-storage", create_if_missing=True)


# Define the Image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")  # Required for OpenCV
    .pip_install(
        # Core & Server
        "fastapi>=0.104.1",
        "uvicorn[standard]>=0.24.0",
        "python-multipart>=0.0.6",
        "pydantic>=2.5.0",
        "pydantic-settings>=2.0.0",
        "requests>=2.31.0",
        "python-dotenv>=1.0.0",

        # Image Processing
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "opencv-python-headless>=4.8.0",

        # AI & ML (Required for Style Transfer / Doodle)
        "torch>=2.0.0",
        "transformers>=4.46.0",  # ✅ Updated version
        "clip-interrogator>=0.6.0",
        "huggingface-hub>=0.16.0",
        
        # ✅ NEW: AI Suggestions Dependencies
        "scikit-learn>=1.3.0",      # For KMeans clustering in cv_features
        "accelerate>=0.25.0",        # For model loading optimization
        "sentencepiece>=0.1.99",     # For Qwen tokenizer

        # Required for poster
        "langgraph>=0.2.0",
        "langchain>=0.1.0",
    )
    # 1. Mount the 'app' source code folder specifically
    .add_local_dir("app", remote_path="/root/backend/app")
    
    # 2. Mount individual files at the root
    .add_local_file("main.py", remote_path="/root/backend/main.py")
    .add_local_file("requirements.txt", remote_path="/root/backend/requirements.txt")
)


@app.function(
  image=image,
  timeout=600, # 10 minutes max
  memory=8192, # 8GB RAM
  gpu="A100", # GPU Config from your request
  min_containers=1, # Keep 1 warm container
  max_containers=5,
  buffer_containers=1,
  scaledown_window=600,
  # 3. MOUNT THE VOLUME
  # Maps persistent storage to /data.
  # Your session_manager.py writes to /data/poster_sessions.db
  volumes={"/data": poster_volume},
  # Attach secrets (Assuming you use .env for API keys)
  secrets=[modal.Secret.from_name("my-app-secrets")]
)
@modal.concurrent(max_inputs=10, target_inputs=8)
@modal.asgi_app()
def fastapi_entrypoint():
  """
  The entrypoint for Modal to start the web server.
  """
  import sys
  import os
  import logging

  # 1. SETUP PATHS
  # We insert /root/backend so Python can find the 'app' package
  sys.path.insert(0, "/root/backend")
  os.chdir("/root/backend")

  # Configure logging
  logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
  )

  logging.info("🚀 Starting Unified Adobe Backend on Modal...")

  # 2. IMPORT MAIN APP
  # This imports the 'app' object from 'backend/app/main.py'
  from app.main import app as fastapi_application

  return fastapi_application