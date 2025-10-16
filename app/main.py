from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
import time

from app.routers import lane, tailgating
from app.config import settings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model storage
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    logger.info("Starting Road Safety Detection API...")
    # Models will be loaded on-demand to save memory
    yield
    # Cleanup
    logger.info("Shutting down...")
    if "lane_detector" in models:
        del models["lane_detector"]
    if "tailgating_model" in models:
        del models["tailgating_model"]

app = FastAPI(
    title="Road Safety Detection API",
    description="API for lane detection and tailgating detection on Indian roads",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure based on your needs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}s")
    return response

# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

# Include routers
app.include_router(lane.router, prefix="/api/v1", tags=["Lane Detection"])
app.include_router(tailgating.router, prefix="/api/v1", tags=["Tailgating Detection"])

@app.get("/")
async def root():
    return {
        "message": "Road Safety Detection API",
        "version": "1.0.0",
        "endpoints": {
            "lane_detection": "/api/v1/lane-detection",
            "tailgating_detection": "/api/v1/tailgating-detection",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": list(models.keys())
    }

# Store models globally for access in routers
app.state.models = models
