"""
Main entry point for the Style Transfer API
This file imports the modular app from the app package
"""
from app.main import app

if __name__ == "__main__":
    import uvicorn
    from app.core.config import settings
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
