# AI Creative Studio API

A production-grade FastAPI application providing unified access to multiple AI-powered image generation, editing, and transformation services. Built with modular architecture, comprehensive routing, and scalable service design for creative workflows.

## Overview

This API platform integrates state-of-the-art AI models for various creative tasks including image generation, style transfer, object segmentation, doodle-to-image conversion, and poster generation. The application is designed with a clean separation of concerns using routers, services, and model abstractions.

## Features

- **AI Suggestions** - Intelligent prompt enhancement and creative suggestions
- **Doodle to Image** - Convert sketches and doodles into realistic images
- **Drag and Drop (DND)** - Interactive object relocation and composition
- **Image Editing** - Advanced AI-powered image editing tools
- **Kontinuous Kontext (KK)** - Advanced compositional editing and generation
- **Poster Generation** - Automated poster creation with customizable text and layouts
- **Replicate Integration** - Access to Replicate's model pipeline ecosystem
- **SAM3 Segmentation** - Segment Anything Model v3 for precise object detection
- **Segment Everything** - Comprehensive scene understanding and segmentation

## Architecture

```

app/
├── ai_suggestions/ # AI-powered prompt enhancement
│ ├── prompts.py # Prompt templates and schemas
│ └── schemas.py # Pydantic models for validation
├── core/ # Core configuration and settings
├── models/ # AI model implementations
│ ├── ai_suggestions.py
│ ├── dnd.py
│ ├── doodle.py
│ ├── edit.py
│ ├── poster.py
│ ├── sam3.py
│ ├── segment_everything.py
│ └── style_transfer.py
├── poster/ # Poster generation system
│ ├── modules/ # Modular components
│ ├── pipeline/ # Generation pipeline
│ └── prompts/ # Poster-specific prompts
├── prompts-replicate/ # Replicate model configurations
│ ├── attribute_schema.json
│ ├── llm_prompt.txt
│ └── vlm_prompt.txt
├── routers/ # FastAPI route handlers
│ ├── ai_suggestions.py
│ ├── dnd.py
│ ├── doodle.py
│ ├── edit.py
│ ├── kk.py
│ ├── poster.py
│ ├── replicate.py
│ ├── sam3.py
│ └── segment_everything.py
├── services/ # Business logic layer
│ ├── dnd_service.py
│ ├── doodle_service.py
│ ├── edit_service.py
│ ├── poster_gen.py
│ ├── sam3_service.py
│ └── segment_everything_service.py
├── utils/ # Shared utilities
│ ├── file_utils.py
│ └── image_utils.py
├── uploads/ # Temporary file storage
└── main.py # Application entry point

```

## Prerequisites

- Python 3.11+
- Virtual environment (recommended)
- API keys for external services (Modal deployed models, Replicate, etc.)

## Installation

### 1. Clone the Repository

```

git clone https://github.com/AirAllergy-GreenBlob/Production-Backend.git
cd Production-Backend

```

### 2. Create Virtual Environment

```

python -m venv venv

```

### 3. Activate Virtual Environment

**Linux/MacOS:**

```

source venv/bin/activate

```

**Windows:**

```

venv\Scripts\activate

```

### 4. Install Dependencies

```

pip install -r requirements.txt

```

### 5. Configure Environment Variables

Create a `.env` file in the root directory:

```

cp .env.example .env

```

Edit `.env` and add your Modal deployment URLs:

```

# Modal Deployment URLs

FLUX_URL=https://your-workspace--flux-app.modal.run
KK_URL=https://your-workspace--kk-app.modal.run
LAMA_CHAT_URL=https://your-workspace--lama-chat.modal.run
QWEN_VL_API_URL=https://your-workspace--qwen-vl.modal.run
LAMA_URL=https://your-workspace--lama-inpaint.modal.run
QWEN_SIMPLE_API_URL=https://your-workspace--qwen-simple.modal.run
SAM3_URL=https://your-workspace--sam3.modal.run
QWEN_VL_4B_URL=https://your-workspace--qwen-vl-4b.modal.run


POSTER_DB_PATH="/home/<USERNAME>/Downloads/poster_data/poster_sessions.db"

```

## Running the Application

### Development Mode

Start the FastAPI development server with auto-reload:

```

python main.py

```

The application will be available at `http://localhost:8000`

### Production Mode

For production deployment, use a production ASGI server like Uvicorn or Gunicorn:

```

uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4

```

Or with Gunicorn:

```

gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

```

## API Documentation

Once the application is running, access the interactive API documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI Schema**: `http://localhost:8000/openapi.json`

## API Endpoints

### Default

- `GET /` - Root endpoint with API information
- `GET /api/v1/health` - Health check endpoint
- `GET /wake` - Wake modals endpoint

### AI Suggestions

- `POST /api/v1/ai/suggestions` - Get AI-powered prompt suggestions
- `POST /api/v1/ai/process` - Process and enhance prompts with AI

### Doodle

- `POST /api/v1/doodle` - Convert sketches and doodles into realistic images

### Drag and Drop

- `POST /api/v1/dnd/relocate` - Relocate objects within images using drag-and-drop coordinates

### SAM3 Segmentation

- `POST /api/v1/sam3/segment` - Segment objects in images using SAM3
- `POST /api/v1/sam3/segment_box` - Segment specific regions using bounding boxes

### Poster Generation

- `POST /api/v1/poster/generate` - Generate complete poster with AI-generated imagery
- `POST /api/v1/poster/generate/answers` - Submit user answers for poster customization
- `POST /api/v1/poster/generate/text` - Handle text placement decisions
- `POST /api/v1/poster/generate/text/apply` - Apply text overlays to generated posters

### Replicate

- `POST /api/v1/replicate` - Run AI pipelines through Replicate's model ecosystem

### Segment Everything

- `POST /api/v1/segment-everything` - Perform comprehensive scene segmentation

### Edit

- `POST /api/v1/edit` - Advanced image editing with AI-powered tools

### Kontinuous Kontext (KK)

- `POST /generate` - Generate images with compositional context control

## Project Components

### Routers

Handle HTTP request/response logic and route definitions. Each router corresponds to a specific AI service and delegates business logic to services.

### Services

Contain the core business logic for each AI model. Services handle API communication with Modal deployments, inference coordination, pre/post-processing, and error handling.

### Models

Low-level model implementations and wrappers for various AI frameworks (PyTorch, Transformers, Diffusers, etc.) deployed on Modal infrastructure.

### Utils

Shared utilities for file handling, image processing, validation, and common operations across services.

### Core

Application configuration, settings management, logging setup, and shared middleware.

## Development

### Adding a New AI Service

1. **Create the model** in `app/models/your_model.py`
2. **Implement the service** in `app/services/your_service.py`
3. **Add the router** in `app/routers/your_router.py`
4. **Register the router** in `app/main.py`
5. **Add Modal URL** to `.env` configuration

Example:

```

# app/routers/your_router.py

from fastapi import APIRouter, File, UploadFile
from app.services.your_service import YourService

router = APIRouter(prefix="/api/v1/your-service", tags=["Your Service"])
service = YourService()

@router.post("/process")
async def process_image(file: UploadFile = File(...)):
result = await service.process(file)
return {"status": "success", "result": result}

```

```

# app/main.py

from app.routers import your_router

app.include_router(your_router.router)

```

### Code Style

This project follows PEP 8 guidelines. Format code using:

```

black app/
isort app/

```

Run linting:

```

flake8 app/
pylint app/

```

## Testing

Run the test suite:

```

pytest tests/

```

Run with coverage:

```

pytest --cov=app tests/

```

## File Uploads

The application accepts file uploads through multipart form data. Uploaded files are temporarily stored in the `uploads/` directory and cleaned up after processing. Maximum upload size is configurable via environment variables.

## Error Handling

The API uses standard HTTP status codes and returns JSON error responses:

```

{
"detail": "Error message",
"status_code": 400,
"error_type": "ValidationError"
}

```

## Performance Optimization

- **Modal Integration**: Heavy AI models run on serverless Modal infrastructure with automatic GPU scaling
- **Async Processing**: All endpoints use async/await for non-blocking I/O
- **Caching**: Response caching for repeated requests
- **Connection Pooling**: HTTP clients use connection pooling for Modal API calls

## Security Considerations

- API key authentication required for production endpoints
- File upload validation and sanitization
- Rate limiting on all public endpoints
- CORS configuration for cross-origin requests
- Input validation using Pydantic schemas
- Secure communication with Modal deployments

## Deployment

### Docker

```

docker build -t ai-creative-studio .
docker run -p 8000:8000 --env-file .env ai-creative-studio

```

### Cloud Platforms

The application is deployment-ready for:

- AWS EC2/ECS/Lambda
- Google Cloud Run
- Azure App Service
- Heroku
- Railway
- Render

## Monitoring and Logging

Logs are written to stdout/stderr and can be aggregated using standard logging tools. The application includes structured logging with request IDs for traceability.

## Architecture Pattern

This application serves as an API gateway that coordinates multiple AI models deployed on Modal infrastructure. Each service communicates with its corresponding Modal deployment, providing a unified interface for clients while leveraging Modal's serverless GPU infrastructure for heavy computation.

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Support

For issues, questions, or contributions:

- Open an issue on GitHub
- Contact the development team
- Check the documentation at `/docs`

## Acknowledgments

This project integrates models and techniques from:

- Hugging Face Transformers and Diffusers
- Replicate API
- Segment Anything Model
- FLUX
- Modal Labs for serverless GPU infrastructure
- And many other open-source AI projects

```

```
