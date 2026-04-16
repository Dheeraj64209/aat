"""
FastAPI application factory.

Mounted pieces:
    /ws/video       — WebSocket for live frame processing
    /upload_frame   — POST single frame (HTTP)
    /api/...        — REST endpoints for violations & stats
    /               — Static dashboard files
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from config import settings
from server.database.db import init_db, close_db
from server.detection.pipeline import DetectionPipeline
from server.routes import api, upload, ws


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup / shutdown hooks."""
    # ── Startup ────────────────────────────────────
    settings.SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    await init_db()

    # Single pipeline owns all models (detector, tracker, violations, OCR)
    application.state.pipeline = DetectionPipeline(settings)
    application.state.latest_annotated_frame = None

    yield

    # ── Shutdown ───────────────────────────────────
    await close_db()


app = FastAPI(
    title="Traffic Violation Detection System",
    version="0.1.0",
    lifespan=lifespan,
)

# ── Routes ─────────────────────────────────────────
app.include_router(ws.router)
app.include_router(api.router, prefix="/api")
app.include_router(upload.router)

# ── Static frontends ───────────────────────────────
# /frontend/ serves the new single-file dashboard
app.mount(
    "/frontend",
    StaticFiles(
        directory=str(settings.BASE_DIR / "frontend"),
        html=True,
    ),
    name="frontend",
)

# / serves the original dashboard (catch-all, must be last)
app.mount(
    "/",
    StaticFiles(
        directory=str(settings.BASE_DIR / "dashboard" / "static"),
        html=True,
    ),
    name="dashboard",
)
