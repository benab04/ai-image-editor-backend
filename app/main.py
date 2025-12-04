"""
Main FastAPI application entry point.
Contains routes for Style Transfer, Doodle, and DND.
"""
import traceback
import time
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

# Import Config
from app.core.config import settings

# Import Routers
from app.routers import kk, style_transfer, doodle, dnd, sam3, poster, ai_suggestions, replicate, segment_everything, edit

# Import Services & Models for Legacy Endpoints
from app.models.style_transfer import StyleTransferByImageRequest, StyleTransferByTextRequest
from app.services.style_transfer_service import StyleTransferService
from app.services.doodle_service import DoodleService

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION
)

def start_instrumentator(app: FastAPI) -> None:
    instr = Instrumentator(
        should_instrument_requests=True,
        should_group_status_codes=True,
        should_ignore_untemplated=True,
    )
    # Add extra default collectors (process, platform, GC, filesystem, etc.)
    instr.instrument(app).expose(app, endpoint="/metrics")

start_instrumentator(app)

# ==========================================
#  YOUR NEW LOGGING MIDDLEWARE
# ==========================================
@app.middleware("http")
async def log_execution_time(request: Request, call_next):
    # 1. Record the start time
    start_time = time.perf_counter()
    
    # 2. Let the request process (goes to your routers: doodle, style_transfer, etc.)
    response = await call_next(request)
    
    # 3. Calculate time taken
    process_time = time.perf_counter() - start_time
    
    # 4. Log it to the console (Terminal)
    # This prints: "API: /api/v1/doodle/process | Time: 0.12345s"
    print(f"API: {request.url.path} | Time: {process_time:.5f}s")
    
    return response

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(style_transfer.router)        # /api/v1/style-transfer/*
app.include_router(doodle.router)                # /api/v1/doodle/*
app.include_router(dnd.router)                   # /api/v1/dnd/*
app.include_router(sam3.router)                  # /api/v1/sam3/*
app.include_router(poster.router)                # /api/v1/poster/*
app.include_router(ai_suggestions.router)        # /api/v1/ai/*
app.include_router(replicate.router)             # /api/v1/replicate/*
app.include_router(segment_everything.router)    # /api/v1/segment-everything/*
app.include_router(edit.router)                  # /api/v1/edit/*
app.include_router(kk.router)                    # /api/v1/generate

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "api_version": "v1"
    }

@app.get("/api/v1/health")
async def health_check():
    """Detailed health check endpoint"""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "api_version": "v1",
        "endpoints": {
            "style_transfer": {
                "by_image": "POST /api/v1/style-transfer/image",
                "by_text": "POST /api/v1/style-transfer/text"
            },
            "doodle": {
                "process": "POST /api/v1/doodle",
            },
            "dnd": {
                "relocate": "POST /api/v1/dnd/relocate"
            },
            "sam3": {
                "segment": "POST /api/v1/sam3/segment",
                "segment_box": "POST /api/v1/sam3/segment_box"
            },
            "poster": {
                "generate_step1": "POST /api/v1/poster/generate",
                "submit_answers": "POST /api/v1/poster/generate/answers",
                "text_decision": "POST /api/v1/poster/generate/text",
                "apply_text": "POST /api/v1/poster/generate/text/apply"
            },
            "Ai-Suggestions":{
                "suggestions": "POST /api/v1/ai/suggestions",
                "apply": "POST /api/v1/ai/process"
            },
            "segment_everything": {
                "segment": "POST /api/v1/segment-everything/"
            },
            "edit": {
                "edit_and_segment": "POST /api/v1/edit/"
            },
            "generate": {
                "kk/generate" : "POST /generate"
            }
        }
    }
@app.get("/wake")
async def wakeModals():
    import os
    import asyncio
    import httpx
    from dotenv import load_dotenv

    # Load environment variables
    load_dotenv()

    # 1. Store URLs in a list for cleaner iteration
    urls = [
        f'{os.getenv("SAM3_URL")}/health',
        f'{os.getenv("FLUX_URL")}/health',
        f'{os.getenv("LAMA_URL")}/health',
        f'{os.getenv("QWEN_SIMPLE_API_URL")}/health',
        f'{os.getenv("QWEN_VL_API_URL")}/health',
        f'{os.getenv("LAMA_CHAT_URL")}/health',
        f'{os.getenv("KK_URL")}/health'
    ]

    valid_urls = [url for url in urls if "None" not in url]

    async def ping_service(client, url):
        try:
            # specific timeout prevents hanging forever on a broken service
            resp = await client.get(url, timeout=10.0)
            return {"url": url, "status": resp.status_code}
        except Exception as e:
            return {"url": url, "error": str(e)}

    # 3. Use httpx.AsyncClient to send requests
    async with httpx.AsyncClient() as client:
        # 4. Create a list of tasks to run concurrently
        tasks = [ping_service(client, url) for url in valid_urls]
        
        # 5. Gather results (run all at once)
        results = await asyncio.gather(*tasks)

    return {"woken_services": results}
    

# # ============================================================================
# # Legacy / Backward-Compatible Endpoints
# # ============================================================================

# @app.post("/api/style-transfer-by-image")
# async def style_transfer_by_image_legacy(request: StyleTransferByImageRequest):
#     """Legacy endpoint for Style Transfer by Image."""
#     try:
#         print(f"\n🎨 Style Transfer (Image) Legacy Request")
#         if not request.source_image or not request.target_image:
#             raise HTTPException(status_code=400, detail="Missing source_image or target_image")
        
#         result = StyleTransferService.transfer_by_image(
#             request.source_image, request.target_image
#         )
#         return result
#     except Exception as e:
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/api/style-transfer-by-text")
# async def style_transfer_by_text_legacy(request: StyleTransferByTextRequest):
#     """Legacy endpoint for Style Transfer by Text."""
#     try:
#         print(f"\n🎨 Style Transfer (Text) Legacy Request: {request.prompt}")
#         if not request.source_image or not request.prompt:
#             raise HTTPException(status_code=400, detail="Missing source_image or prompt")
        
#         result = StyleTransferService.transfer_by_text(
#             request.source_image, request.prompt
#         )
#         return result
#     except Exception as e:
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/api/doodle")
# async def process_doodle_legacy(request: DoodleRequest):
    """Legacy endpoint for Doodle Processing."""
    try:
        print("\n🎨 Doodle Processing Legacy Request")
        if not request.original_image or not request.doodle_image or not request.composite_image:
            raise HTTPException(status_code=400, detail="Missing required images")
        
        result = DoodleService.process_doodle(
            request.original_image, request.doodle_image, request.composite_image
        )
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# Local development entry point
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)