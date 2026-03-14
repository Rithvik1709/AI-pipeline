"""
Render Module — Final Video Assembly
======================================
Combines all pipeline artefacts into a single polished final_ad_{job_id}.mp4.

Assembly steps
──────────────
  1. Concatenate  — joins all per-scene clips (scene1.mp4 … sceneN.mp4)
                    using the concat demuxer (stream-copy, no re-encode)

  2. Voiceover    — mixes the voiceover.mp3 into the combined video;
                    also overlays per-scene caption text using FFmpeg drawtext.
                    Audio is re-encoded to AAC 192 kbps.

  3. Color grade  — applies a subtle S-curve contrast boost, +10% saturation,
                    and a mild unsharp mask for a broadcast-ready look.

  4. Export       — H.264 / AAC, CRF 20, fast-start flag for web streaming.

Output: assets/output/final_ad_{job_id}.mp4
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Caption style defaults (overridable via env vars) ───────────────────────────
_CAP = {
    "fontsize":    int(os.getenv("CAPTION_FONT_SIZE", "42")),
    "fontcolor":   "white",
    "shadow_color":"black@0.85",
    "shadow_x":    2,
    "shadow_y":    2,
    "box":         1,
    "boxcolor":    "black@0.45",
    "boxborder":   10,
}


# ── Public API ──────────────────────────────────────────────────────────────────
async def assemble_final_video(
    clip_paths: List[str],
    voiceover_path: str,
    script: dict,
    job_id: str,
    assets_dir: str = "assets",
) -> str:
    """
    Assemble the final marketing video from clips + audio.

    Returns the absolute path of the finished final_ad_{job_id}.mp4.
    """
    output_dir = Path(assets_dir) / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_dir   = Path(assets_dir) / "videos" / f"job_{job_id}"
    final_path = str(output_dir / f"final_ad_{job_id}.mp4")

    # ── Step A : Concatenate clips ─────────────────────────────────────────────
    logger.info("  [render] Concatenating clips…")
    concat_path = str(temp_dir / "concat.mp4")
    await _concat_clips(clip_paths, concat_path)

    # ── Step B : Add voiceover + captions ─────────────────────────────────────
    logger.info("  [render] Adding voiceover & captions…")
    captioned_path = str(temp_dir / "captioned.mp4")
    await _add_audio_and_captions(
        video_path    = concat_path,
        audio_path    = voiceover_path,
        scenes        = script.get("scenes", []),
        output_path   = captioned_path,
        title         = script.get("title", ""),
        cta           = script.get("cta", ""),
    )

    # ── Step C : Color grade + final export ───────────────────────────────────
    logger.info("  [render] Applying color grade…")
    await _color_grade(captioned_path, final_path)

    # ── Verify output ──────────────────────────────────────────────────────────
    if not Path(final_path).exists():
        raise FileNotFoundError(f"Final video was not created: {final_path}")

    size_mb = Path(final_path).stat().st_size / (1024 ** 2)
    logger.info(f"  ✓ Final video: {final_path}  ({size_mb:.1f} MB)")
    return final_path


# ── Step A : Clip concatenation ─────────────────────────────────────────────────
async def _concat_clips(clip_paths: List[str], output_path: str) -> None:
    """
    Concatenate clips using FFmpeg concat demuxer (bitstream-level copy).
    All clips must share the same codec / resolution — guaranteed by video_generator.py.
    """
    list_file = str(Path(output_path).parent / f"concat_list_{Path(output_path).stem}.txt")
    with open(list_file, "w") as fh:
        for p in clip_paths:
            fh.write(f"file '{Path(p).absolute()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f",    "concat",
        "-safe", "0",
        "-i",    list_file,
        "-c",    "copy",
        output_path,
    ]
    await _run(cmd, "concat")
    Path(list_file).unlink(missing_ok=True)


# ── Step B : Audio mix + caption overlay ────────────────────────────────────────
async def _add_audio_and_captions(
    video_path:  str,
    audio_path:  str,
    scenes:      List[dict],
    output_path: str,
    title:       str = "",
    cta:         str = "",
) -> None:
    """
    Mix voiceover into the video and overlay per-scene caption text.

    Uses a filter_complex graph:
      [0:v] → drawtext filters → [vout]
      [1:a] → aformat          → [aout]
    """
    caption_filters = _build_caption_filters(scenes, cta)
    font_arg        = _font_arg()

    # Build filter_complex string
    if caption_filters:
        text_chain = "[0:v]" + ",".join(caption_filters) + "[vout]"
    else:
        text_chain = "[0:v]null[vout]"

    audio_chain = "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[aout]"

    filter_complex = f"{text_chain};{audio_chain}"

    cmd = [
        "ffmpeg", "-y",
        "-i",            video_path,
        "-i",            audio_path,
        "-filter_complex", filter_complex,
        "-map",          "[vout]",
        "-map",          "[aout]",
        "-c:v",          "libx264",
        "-preset",       "medium",
        "-crf",          "21",
        "-c:a",          "aac",
        "-b:a",          "192k",
        "-pix_fmt",      "yuv420p",
        "-movflags",     "+faststart",
        "-shortest",     # end when shorter stream ends
        output_path,
    ]
    await _run(cmd, "audio+captions")


def _build_caption_filters(scenes: List[dict], cta: str = "") -> List[str]:
    """
    Build one drawtext filter expression per scene, plus an optional CTA card
    at the very end.  Each filter is time-gated with enable='between(t,…,…)'.
    """
    filters     = []
    current_t   = 0.0
    font_arg    = _font_arg()

    for scene in scenes:
        dur     = max(1, scene.get("duration_seconds", 5))
        caption = (scene.get("caption") or "").strip()

        if caption:
            start = current_t + 0.25
            end   = current_t + dur - 0.25
            safe  = _escape_drawtext(caption)
            f = (
                f"drawtext=text='{safe}'"
                f"{font_arg}"
                f":fontsize={_CAP['fontsize']}"
                f":fontcolor={_CAP['fontcolor']}"
                f":shadowcolor={_CAP['shadow_color']}"
                f":shadowx={_CAP['shadow_x']}"
                f":shadowy={_CAP['shadow_y']}"
                f":box={_CAP['box']}"
                f":boxcolor={_CAP['boxcolor']}"
                f":boxborderw={_CAP['boxborder']}"
                f":x=(w-text_w)/2"        # centred horizontally
                f":y=h-text_h-55"         # near bottom
                f":enable='between(t,{start:.3f},{end:.3f})'"
            )
            filters.append(f)

        current_t += dur

    # CTA card in the last 3 seconds
    if cta and current_t > 3:
        safe_cta = _escape_drawtext(cta)
        cta_start = current_t - 3.0
        f_cta = (
            f"drawtext=text='{safe_cta}'"
            f"{font_arg}"
            f":fontsize={int(_CAP['fontsize'] * 1.15)}"
            f":fontcolor=yellow"
            f":shadowcolor=black@0.9"
            f":shadowx=3:shadowy=3"
            f":box=1:boxcolor=black@0.55:boxborderw=14"
            f":x=(w-text_w)/2"
            f":y=(h-text_h)/2"        # vertically centred for CTA
            f":enable='between(t,{cta_start:.3f},{current_t:.3f})'"
        )
        filters.append(f_cta)

    return filters


def _escape_drawtext(text: str) -> str:
    """Escape characters that have special meaning in FFmpeg drawtext expressions."""
    return (
        text
        .replace("\\", "\\\\")
        .replace("'",  "\\'")
        .replace(":",  "\\:")
        .replace("%",  "\\%")
    )


def _font_arg() -> str:
    """Return the :fontfile= argument if a bold font is found on this system."""
    candidates = [
        # macOS
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf",
        # Ubuntu / Debian
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        # Generic
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        # WSL
        "/mnt/c/Windows/Fonts/arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return f":fontfile='{path}'"
    return ""          # FFmpeg will use its built-in default font


# ── Step C : Color grade ────────────────────────────────────────────────────────
async def _color_grade(input_path: str, output_path: str) -> None:
    """
    Apply a subtle broadcast-style color grade:
      • Slight warm contrast boost via curves
      • +10% saturation
      • Mild unsharp mask (sharpening)
    """
    vf = (
        # Slight S-curve: lift shadows a touch, brighten mids
        "curves="
        "r='0/0 0.25/0.27 0.75/0.78 1/1':"
        "g='0/0 0.25/0.26 0.75/0.77 1/1':"
        "b='0/0 0.25/0.25 0.75/0.76 1/1',"
        # Saturation & brightness
        "eq=brightness=0.02:contrast=1.04:saturation=1.10,"
        # Sharpening
        "unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount=0.4"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i",        input_path,
        "-vf",       vf,
        "-c:v",      "libx264",
        "-preset",   "medium",
        "-crf",      "20",
        "-c:a",      "copy",
        "-pix_fmt",  "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]
    await _run(cmd, "color-grade")


# ── FFmpeg runner ────────────────────────────────────────────────────────────────
async def _run(cmd: List[str], label: str = "ffmpeg") -> None:
    """Execute an FFmpeg command asynchronously; raise RuntimeError on failure."""
    logger.debug(f"[{label}]  {' '.join(cmd)}")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()

    if proc.returncode != 0:
        err  = (stderr or b"").decode("utf-8", errors="replace")
        tail = err[-1000:] if len(err) > 1000 else err
        logger.error(f"[{label}] FFmpeg error:\n{tail}")
        raise RuntimeError(
            f"FFmpeg [{label}] failed with exit code {proc.returncode}:\n{tail}"
        )
