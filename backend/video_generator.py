"""
Video Generator Module
=======================
Converts each storyboard PNG into a short .mp4 clip using FFmpeg.

Visual motion is added via the  zoompan  filter (Ken Burns effect), giving
static images a dynamic, cinematic feel.  The camera movement type is read
from the scene dict so each scene gets a unique direction.

Camera movement → FFmpeg zoompan expression mapping
────────────────────────────────────────────────────
  zoom_in   — slow push into centre
  zoom_out  — pull back from 1.5× to 1.0×
  pan_left  — pan rightward across a 1.3× zoomed image   (visually moves left)
  pan_right — pan leftward across a 1.3× zoomed image    (visually moves right)
  static    — very slight zoom-hold (1.05×)

Clip output location: assets/videos/job_{job_id}/scene{N}.mp4
"""

import asyncio
import logging
import os
import subprocess
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

# ── Camera effect definitions ───────────────────────────────────────────────────
# {frames} is replaced with the actual frame count before passing to FFmpeg
_CAMERA_EFFECTS: dict[str, str] = {
    "zoom_in":   "z='min(zoom+0.0015,1.5)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
    "zoom_out":  "z='if(lte(zoom,1.0),1.5,max(1.001,zoom-0.0015))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
    "pan_left":  "z='1.3':x='iw-iw/zoom-on*(iw-iw/zoom)/({frames})':y='ih/2-(ih/zoom/2)'",
    "pan_right": "z='1.3':x='on*(iw-iw/zoom)/({frames})':y='ih/2-(ih/zoom/2)'",
    "static":    "z='1.05':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
}


# ── Public API ──────────────────────────────────────────────────────────────────
async def generate_video_clips(
    image_paths: List[str],
    scenes: List[dict],
    job_id: str,
    total_duration: int,
    assets_dir: str = "assets",
) -> List[str]:
    """
    Convert every storyboard image into a motion video clip.

    Returns a list of absolute paths to the generated .mp4 files.
    Raises EnvironmentError if FFmpeg is not installed.
    """
    videos_dir = Path(assets_dir) / "videos" / f"job_{job_id}"
    videos_dir.mkdir(parents=True, exist_ok=True)

    if not _ffmpeg_available():
        raise EnvironmentError(
            "FFmpeg not found in PATH.  "
            "Install it with:  brew install ffmpeg  (macOS)  "
            "or  sudo apt install ffmpeg  (Ubuntu/Debian)"
        )

    fps    = int(os.getenv("VIDEO_FPS",    "30"))
    width  = int(os.getenv("VIDEO_WIDTH",  "1280"))
    height = int(os.getenv("VIDEO_HEIGHT", "720"))

    clip_paths: List[str] = []

    for img_path, scene in zip(image_paths, scenes):
        n         = scene.get("scene_number", len(clip_paths) + 1)
        duration  = max(3, scene.get("duration_seconds", 5))
        movement  = scene.get("camera_movement", "zoom_in")
        out_path  = str(videos_dir / f"scene{n}.mp4")

        logger.info(f"  Scene {n}: {duration}s | {movement} | {Path(img_path).name}")

        try:
            await _make_clip(img_path, out_path, duration, movement, fps, width, height)
            clip_paths.append(out_path)
            logger.info(f"  ✓ scene{n}.mp4")

        except Exception as exc:
            logger.warning(f"  ⚠ Ken-Burns clip failed ({exc}) — retrying without effect")
            try:
                await _make_clip_simple(img_path, out_path, duration, fps, width, height)
                clip_paths.append(out_path)
                logger.info(f"  ✓ scene{n}.mp4 (simple fallback)")
            except Exception as exc2:
                raise RuntimeError(f"Cannot create video clip for scene {n}: {exc2}") from exc2

    return clip_paths


# ── Ken Burns clip ──────────────────────────────────────────────────────────────
async def _make_clip(
    image_path: str,
    output_path: str,
    duration: int,
    movement: str,
    fps: int,
    width: int,
    height: int,
) -> None:
    """Create a video clip with Ken Burns motion effect."""
    frames      = duration * fps
    zoompan_expr = _CAMERA_EFFECTS.get(movement, _CAMERA_EFFECTS["static"])
    zoompan_expr = zoompan_expr.replace("{frames}", str(frames))

    fade_sec = min(0.4, duration * 0.08)   # fade in/out duration

    vf = (
        # 1. Scale & pad to target resolution
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        # 2. Ken Burns motion
        f"zoompan={zoompan_expr}:d={frames}:s={width}x{height}:fps={fps},"
        # 3. Fade in / fade out
        f"fade=t=in:st=0:d={fade_sec},"
        f"fade=t=out:st={duration - fade_sec}:d={fade_sec}"
    )

    cmd = [
        "ffmpeg", "-y",
        "-loop",  "1",
        "-i",     image_path,
        "-vf",    vf,
        "-t",     str(duration),
        "-c:v",   "libx264",
        "-preset","fast",
        "-crf",   "23",
        "-pix_fmt","yuv420p",
        "-movflags","+faststart",
        "-an",                  # no audio track in individual clips
        output_path,
    ]
    await _run_ffmpeg(cmd, f"KenBurns-scene")


# ── Simple (no-effect) fallback clip ───────────────────────────────────────────
async def _make_clip_simple(
    image_path: str,
    output_path: str,
    duration: int,
    fps: int,
    width: int,
    height: int,
) -> None:
    """Create a plain static clip (no Ken Burns) — used as a fallback."""
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop",  "1",
        "-i",     image_path,
        "-vf",    vf,
        "-t",     str(duration),
        "-c:v",   "libx264",
        "-preset","fast",
        "-crf",   "23",
        "-pix_fmt","yuv420p",
        "-an",
        output_path,
    ]
    await _run_ffmpeg(cmd, "SimpleClip")


# ── FFmpeg helpers ──────────────────────────────────────────────────────────────
async def _run_ffmpeg(cmd: List[str], label: str = "FFmpeg") -> None:
    """Execute an FFmpeg command asynchronously; raise RuntimeError on failure."""
    logger.debug(f"[{label}] {' '.join(cmd)}")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()

    if proc.returncode != 0:
        err = (stderr or b"").decode("utf-8", errors="replace")
        tail = err[-800:] if len(err) > 800 else err
        logger.error(f"[{label}] FFmpeg exited {proc.returncode}:\n{tail}")
        raise RuntimeError(f"FFmpeg [{label}] failed (exit {proc.returncode}):\n{tail}")


def _ffmpeg_available() -> bool:
    """Return True if the ffmpeg binary is reachable on PATH."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
