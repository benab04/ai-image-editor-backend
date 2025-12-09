import time
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
# from prometheus_fastapi_instrumentator import Instrumentator

# Import Config
from app.core.config import settings

# Import Routers
from app.routers import kk, style_transfer, doodle, dnd, sam3, poster, ai_suggestions, replicate, segment_everything, edit

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION
)


# ==========================================
#  YOUR NEW LOGGING MIDDLEWARE
# ==========================================
# Instrumentator().instrument(app).expose(app)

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


@app.get("/robots.txt")
async def robots():
    """Serve robots.txt to prevent bot access"""
    robots_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "robots.txt")
    return FileResponse(robots_path, media_type="text/plain")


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
            "Ai-Suggestions": {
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
                "kk/generate": "POST /generate"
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
        f'{os.getenv("LAMA_URL")}/start',
        f'{os.getenv("QWEN_SIMPLE_API_URL")}/health',
        f'{os.getenv("QWEN_VL_API_URL")}/',
        f'{os.getenv("LAMA_CHAT_URL")}/',
        f'{os.getenv("KK_URL")}/health',
        f'{os.getenv("FLUX_FILL_URL")}/health'
    ]

    valid_urls = [url for url in urls if "None" not in url]

    async def ping_service(client, url):
        try:
            # specific timeout prevents hanging forever on a broken service
            resp = await client.get(url, timeout=10.0)
            # print(f"Woke service at {url} with status {resp.status_code}")
            return {"url": url, "status": resp.status_code}
        except Exception as e:
            return {"url": url, "error": str(e)}

    # 3. Use httpx.AsyncClient to send requests
    async with httpx.AsyncClient() as client:
        # 4. Create a list of tasks to run concurrently
        tasks = [ping_service(client, url) for url in valid_urls]

        # 5. Gather results (run all at once)
        results = await asyncio.gather(*tasks)
    # print(results)
    return {"woken_services": results}


# Local development entry point
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
