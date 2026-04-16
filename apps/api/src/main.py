"""
Math Tutor API - Main FastAPI Application

This is the entry point for the FastAPI backend. It provides the /chat endpoint
for the tutoring interface and handles request routing.
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import chat
from .routes.chat import init_chat_adapter, init_demo_adapters

# Load environment variables
load_dotenv()


def _init_tinker() -> None:
    """Initialize Tinker adapters for chat and demo mode."""
    base_model = os.getenv("TINKER_BASE_MODEL")
    checkpoint = os.getenv("TINKER_CHECKPOINT")

    if not base_model or not checkpoint:
        print("⚠️  Tinker not configured (set TINKER_BASE_MODEL and TINKER_CHECKPOINT)")
        return

    api_key = os.getenv("TINKER_API_KEY")
    if not api_key:
        print("⚠️  Tinker disabled: TINKER_API_KEY not set")
        return

    import tinker
    from .models.tinker import TinkerAdapter

    print("🔌 Connecting to Tinker...")
    service_client = tinker.ServiceClient(api_key=api_key)

    print(f"   Custom checkpoint: {checkpoint}")
    custom_adapter = TinkerAdapter(service_client, model_name=checkpoint, base_model=base_model)
    init_chat_adapter(custom_adapter)
    print("✅ Chat mode initialized (custom checkpoint)")

    print(f"   Base model: {base_model}")
    base_adapter = TinkerAdapter(service_client, model_name=base_model)

    large_model = os.getenv("TINKER_LARGE_MODEL")
    large_adapter = None
    if large_model:
        print(f"   Large model: {large_model}")
        large_adapter = TinkerAdapter(service_client, model_name=large_model)

    init_demo_adapters(base_adapter, custom_adapter, large_adapter)
    print("✅ Demo mode initialized")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events."""
    print("🚀 Starting Math Tutor API...")
    _init_tinker()
    yield
    print("👋 Shutting down Math Tutor API...")


# Create FastAPI application
app = FastAPI(
    title="Math Tutor API",
    description="AI-powered math tutoring assistant for Ontario K-12 curriculum",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS
cors_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat.router)


@app.get("/")
async def root():
    """Root endpoint - API status check."""
    return {
        "name": "Math Tutor API",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}

