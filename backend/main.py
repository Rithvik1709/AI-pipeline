"""
AI Marketing Video Generator — FastAPI Backend
================================================
Main orchestration layer.  Accepts a marketing brief via POST /generate-video,
runs all 5 pipeline stages in sequence, and returns the path to the final video.

Pipeline stages
  1. Script Generation    — GPT-4 → structured JSON
  2. Storyboard Generation— Stable Diffusion / DALL-E 3 → scene images
  3. Video Clip Creation  — FFmpeg Ken-Burns → per-scene .mp4 clips
  4. Voiceover Generation — OpenAI TTS / ElevenLabs → voiceover.mp3
  5. Final Assembly       — FFmpeg concat + audio + captions → final_ad.mp4
"""

import os
import sys
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional
from dotenv import load_dotenv

# ── Load environment variables ─────────────────────────────────────────────────
load_dotenv()

# ── Make sure sibling modules are importable when run directly ─────────────────
sys.path.insert(0, str(Path(__file__).parent))

from script_generator import generate_script
from storyboard_generator import generate_storyboards
from video_generator import generate_video_clips
from voiceover import generate_voiceover
from render import assemble_final_video

# ── Logging Setup ───────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(__file__).parent.parent / "pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger("main")

# ── Directory Bootstrap ─────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
ASSETS_DIR = BASE_DIR / "assets"
for _sub in ("images", "videos", "audio", "output"):
    (ASSETS_DIR / _sub).mkdir(parents=True, exist_ok=True)


# ── FastAPI Lifecycle ───────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀  AI Marketing Video Generator — backend starting up")
    logger.info(f"    Assets directory : {ASSETS_DIR}")
    logger.info(f"    OpenAI key set   : {'YES' if os.getenv('OPENAI_API_KEY') else 'NO  ← set OPENAI_API_KEY in .env'}")
    yield
    logger.info("🛑  Backend shutting down")


app = FastAPI(
    title="AI Marketing Video Generator",
    description="End-to-end pipeline: marketing brief → rendered .mp4",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins so the Streamlit frontend (different port) can call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated assets as static files
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


# ── Request / Response schemas ──────────────────────────────────────────────────
class VideoRequest(BaseModel):
    brand: str          = Field(...,          min_length=1, description="Brand name, e.g. 'PhonePe'")
    product: str        = Field(...,          min_length=1, description="Product or service, e.g. 'UPI cashback'")
    campaign_goal: str  = Field("brand awareness",         description="Primary campaign objective")
    duration: int       = Field(20,           ge=5, le=60,  description="Target video duration in seconds (5–60)")
    platform: str       = Field("Instagram",               description="Instagram | TikTok | YouTube")
    style: str          = Field("cinematic",               description="cinematic | vibrant | minimal | corporate")

    model_config = {
        "json_schema_extra": {
            "example": {
                "brand": "PhonePe",
                "product": "UPI cashback",
                "campaign_goal": "drive app installs and cashback awareness",
                "duration": 20,
                "platform": "Instagram",
                "style": "vibrant",
            }
        }
    }


class VideoResponse(BaseModel):
    job_id: str
    status: str
    video_path: str
    download_url: str
    script: dict


# ── Health Check ────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    """Quick liveness probe."""
    return {
        "status": "healthy",
        "service": "AI Marketing Video Generator",
        "version": "1.0.0",
        "openai_key_configured": bool(os.getenv("OPENAI_API_KEY")),
    }


# ── Main Pipeline Endpoint ──────────────────────────────────────────────────────
@app.post("/generate-video", response_model=VideoResponse, tags=["Pipeline"])
async def generate_video_endpoint(request: VideoRequest):
    """
    Full 5-stage AI video generation pipeline.

    Accepts a marketing brief and returns the path to the rendered final_ad.mp4.
    Typical end-to-end time: 60–180 seconds depending on GPU/API availability.
    """
    job_id = str(uuid.uuid4())[:8].upper()

    logger.info("╔═══════════════════════════════════════════════════════")
    logger.info(f"║  Job [{job_id}]  STARTED")
    logger.info(f"║  Brand    : {request.brand}")
    logger.info(f"║  Product  : {request.product}")
    logger.info(f"║  Goal     : {request.campaign_goal}")
    logger.info(f"║  Duration : {request.duration}s  |  Platform : {request.platform}  |  Style : {request.style}")
    logger.info("╚═══════════════════════════════════════════════════════")

    try:
        # ── Stage 1 : Script Generation ────────────────────────────────────────
        logger.info(f"[{job_id}] ▶ Stage 1/5 — Script generation")
        script = await generate_script(
            brand=request.brand,
            product=request.product,
            campaign_goal=request.campaign_goal,
            duration=request.duration,
            platform=request.platform,
        )
        logger.info(f"[{job_id}]   ✓ '{script['title']}' — {len(script['scenes'])} scenes")

        # ── Stage 2 : Storyboard Images ────────────────────────────────────────
        logger.info(f"[{job_id}] ▶ Stage 2/5 — Storyboard generation")
        image_paths = await generate_storyboards(
            scenes=script["scenes"],
            job_id=job_id,
            style=request.style,
            assets_dir=str(ASSETS_DIR),
        )
        logger.info(f"[{job_id}]   ✓ {len(image_paths)} images generated")

        # ── Stage 3 : Video Clips ──────────────────────────────────────────────
        logger.info(f"[{job_id}] ▶ Stage 3/5 — Video clip generation")
        clip_paths = await generate_video_clips(
            image_paths=image_paths,
            scenes=script["scenes"],
            job_id=job_id,
            total_duration=request.duration,
            assets_dir=str(ASSETS_DIR),
        )
        logger.info(f"[{job_id}]   ✓ {len(clip_paths)} clips created")

        # ── Stage 4 : Voiceover ────────────────────────────────────────────────
        logger.info(f"[{job_id}] ▶ Stage 4/5 — Voiceover generation")
        voiceover_path = await generate_voiceover(
            script=script,
            job_id=job_id,
            platform=request.platform,
            assets_dir=str(ASSETS_DIR),
        )
        logger.info(f"[{job_id}]   ✓ Voiceover: {voiceover_path}")

        # ── Stage 5 : Final Assembly ───────────────────────────────────────────
        logger.info(f"[{job_id}] ▶ Stage 5/5 — Final video assembly")
        final_video_path = await assemble_final_video(
            clip_paths=clip_paths,
            voiceover_path=voiceover_path,
            script=script,
            job_id=job_id,
            assets_dir=str(ASSETS_DIR),
        )

        download_url = f"/assets/output/{Path(final_video_path).name}"
        logger.info(f"[{job_id}] ✅  DONE → {final_video_path}")

        return VideoResponse(
            job_id=job_id,
            status="completed",
            video_path=str(final_video_path),
            download_url=download_url,
            script=script,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"[{job_id}] ❌  Pipeline failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline failed at job [{job_id}]: {exc}",
        )


# ── Download Endpoint ───────────────────────────────────────────────────────────
@app.get("/download/{filename}", tags=["Pipeline"])
async def download_video(filename: str):
    """Stream a generated video file by name."""
    file_path = ASSETS_DIR / "output" / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Video '{filename}' not found")
    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=filename,
    )


# ── Dev entrypoint ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
