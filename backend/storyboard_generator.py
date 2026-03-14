"""
Storyboard Generator Module
============================
Generates one PNG image per scene using one of three backends, chosen
automatically at runtime:

  Priority 1 — Stable Diffusion (local GPU, diffusers)
               Set  USE_STABLE_DIFFUSION=true  in .env and ensure a CUDA / MPS
               GPU is available.  Optional LoRA weights can be applied via
               SD_LORA_PATH.

  Priority 2 — DALL-E 3 (OpenAI API)
               Used whenever OPENAI_API_KEY is present and SD is not enabled.
               Costs ~$0.04 per image at standard quality.

  Priority 3 — Pillow placeholder
               Colourful gradient images with scene metadata overlaid.
               No cost, no GPU.  Perfect for local testing.

All images are saved to:
  assets/images/job_{job_id}/scene{N}.png
"""

import os
import asyncio
import colorsys
import logging
import struct
import zlib
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Visual style tags appended to every SD / DALL-E prompt ─────────────────────
_STYLE_TAGS: dict[str, str] = {
    "cinematic":  "cinematic lighting, dramatic shadows, anamorphic lens flare, film grain, movie still",
    "vibrant":    "vibrant saturated colors, bold graphic composition, energetic mood, pop art aesthetic",
    "minimal":    "clean minimal design, soft diffused lighting, white background, product photography",
    "corporate":  "professional corporate photography, clean bright office, business aesthetic, trust",
}

_QUALITY_TAGS = "8k resolution, photorealistic, sharp focus, high detail, professional photography, award winning"
_NEGATIVE_BASE = (
    "blurry, low quality, pixelated, watermark, text overlay, logo, distorted faces, "
    "ugly, amateur photography, oversaturated, unrealistic"
)


# ── Public API ──────────────────────────────────────────────────────────────────
async def generate_storyboards(
    scenes: List[dict],
    job_id: str,
    style: str = "cinematic",
    assets_dir: str = "assets",
) -> List[str]:
    """
    Generate one image per scene and return a list of file paths.

    Each image is saved as  assets/images/job_{job_id}/scene{N}.png
    Falls back to a lower-tier generator on any per-scene error.
    """
    images_dir = Path(assets_dir) / "images" / f"job_{job_id}"
    images_dir.mkdir(parents=True, exist_ok=True)

    style_tag    = _STYLE_TAGS.get(style, _STYLE_TAGS["cinematic"])
    generator    = _select_generator()
    logger.info(f"Storyboard generator: {generator.upper()}  |  style: {style}")

    image_paths: List[str] = []

    for scene in scenes:
        n           = scene["scene_number"]
        output_path = str(images_dir / f"scene{n}.png")

        base_prompt     = scene.get("image_prompt", f"cinematic marketing scene {n}")
        enhanced_prompt = f"{base_prompt}, {style_tag}, {_QUALITY_TAGS}"
        negative_prompt = scene.get("negative_prompt", "") + ", " + _NEGATIVE_BASE

        logger.info(f"  Scene {n}/{len(scenes)}  [{generator}]")

        try:
            if generator == "stable_diffusion":
                path = await _generate_sd(enhanced_prompt, negative_prompt, output_path)
            elif generator == "dalle":
                path = await _generate_dalle(enhanced_prompt, output_path)
            else:
                path = await _generate_placeholder(n, len(scenes), scene.get("caption", ""), output_path)

            image_paths.append(path)
            logger.info(f"  ✓ scene{n}.png  →  {path}")

        except Exception as exc:
            logger.warning(f"  ⚠ Scene {n} [{generator}] failed: {exc}  — falling back to placeholder")
            path = await _generate_placeholder(n, len(scenes), scene.get("caption", ""), output_path)
            image_paths.append(path)

    return image_paths


# ── Generator selection ─────────────────────────────────────────────────────────
def _select_generator() -> str:
    if os.getenv("USE_STABLE_DIFFUSION", "false").lower() == "true":
        try:
            import torch
            from diffusers import StableDiffusionPipeline  # noqa: F401
            if torch.cuda.is_available() or getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "stable_diffusion"
            logger.warning("USE_STABLE_DIFFUSION=true but no GPU detected — falling back")
        except ImportError:
            logger.warning("diffusers not installed — falling back to DALL-E")

    if os.getenv("OPENAI_API_KEY"):
        return "dalle"

    logger.warning("No image API configured — using Pillow placeholder images")
    return "placeholder"


# ── Backend 1 : Stable Diffusion ────────────────────────────────────────────────
_sd_pipe = None   # module-level singleton — loaded once, reused for all scenes


async def _generate_sd(prompt: str, negative_prompt: str, output_path: str) -> str:
    """Offload blocking SD inference to a thread-pool executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, _sd_sync, prompt, negative_prompt, output_path
    )


def _sd_sync(prompt: str, negative_prompt: str, output_path: str) -> str:
    """Synchronous Stable Diffusion image generation (runs in a thread)."""
    global _sd_pipe
    import torch
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    if _sd_pipe is None:
        model_id = os.getenv("SD_MODEL_ID", "runwayml/stable-diffusion-v1-5")
        device   = (
            "cuda" if torch.cuda.is_available()
            else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu"
        )
        dtype = torch.float16 if device != "cpu" else torch.float32

        logger.info(f"Loading SD model '{model_id}' on {device} ({dtype})")

        _sd_pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        _sd_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            _sd_pipe.scheduler.config
        )
        _sd_pipe = _sd_pipe.to(device)
        _sd_pipe.enable_attention_slicing()

        # Optional LoRA for consistent brand style
        lora_path = os.getenv("SD_LORA_PATH", "")
        if lora_path and Path(lora_path).exists():
            logger.info(f"Loading LoRA weights from {lora_path}")
            _sd_pipe.load_lora_weights(lora_path)
        elif lora_path:
            logger.warning(f"SD_LORA_PATH set but not found: {lora_path}")

    image = _sd_pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=int(os.getenv("SD_WIDTH", "1280")),
        height=int(os.getenv("SD_HEIGHT", "720")),
        num_inference_steps=int(os.getenv("SD_STEPS", "30")),
        guidance_scale=float(os.getenv("SD_CFG_SCALE", "7.5")),
    ).images[0]

    image.save(output_path, "PNG")
    return output_path


# ── Backend 2 : DALL-E 3 ────────────────────────────────────────────────────────
async def _generate_dalle(prompt: str, output_path: str) -> str:
    """Generate an image via OpenAI DALL-E 3 and download it to disk."""
    import httpx
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # DALL-E 3 max prompt length is 4 000 characters
    truncated = prompt[:3900]

    response = await client.images.generate(
        model="dall-e-3",
        prompt=truncated,
        size="1792x1024",    # closest 16:9 option
        quality="standard",
        n=1,
    )

    image_url = response.data[0].url
    async with httpx.AsyncClient(timeout=60.0) as http:
        img_resp = await http.get(image_url)
        img_resp.raise_for_status()
        Path(output_path).write_bytes(img_resp.content)

    return output_path


# ── Backend 3 : Pillow gradient placeholder ─────────────────────────────────────
async def _generate_placeholder(
    scene_num: int,
    total_scenes: int,
    caption: str,
    output_path: str,
) -> str:
    """Non-blocking wrapper around the synchronous Pillow generator."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, _placeholder_sync, scene_num, total_scenes, caption, output_path
    )


def _placeholder_sync(
    scene_num: int,
    total_scenes: int,
    caption: str,
    output_path: str,
) -> str:
    """
    Create a 1280×720 gradient image with scene number and caption overlaid.
    Each scene gets a distinct hue so the storyboard is visually varied.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont

        W, H = 1280, 720

        # Unique hue per scene
        hue     = ((scene_num - 1) / max(total_scenes, 1)) % 1.0
        color1  = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 0.70, 0.35))
        color2  = tuple(int(c * 255) for c in colorsys.hsv_to_rgb((hue + 0.12) % 1.0, 0.90, 0.85))

        # Horizontal gradient
        img  = Image.new("RGB", (W, H))
        draw = ImageDraw.Draw(img)
        for x in range(W):
            t = x / W
            r = int(color1[0] * (1 - t) + color2[0] * t)
            g = int(color1[1] * (1 - t) + color2[1] * t)
            b = int(color1[2] * (1 - t) + color2[2] * t)
            draw.line([(x, 0), (x, H)], fill=(r, g, b))

        # Semi-transparent dark overlay for text legibility
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 100))
        img     = img.convert("RGBA")
        img     = Image.alpha_composite(img, overlay).convert("RGB")
        draw    = ImageDraw.Draw(img)

        # Load fonts (try system paths, fall back to default)
        font_candidates = [
            "/System/Library/Fonts/Helvetica.ttc",    # macOS
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # Linux
            "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        ]
        def _load_font(size: int):
            for fp in font_candidates:
                if Path(fp).exists():
                    try:
                        return ImageFont.truetype(fp, size)
                    except Exception:
                        continue
            return ImageFont.load_default()

        fnt_big   = _load_font(80)
        fnt_small = _load_font(38)

        # Scene label
        draw.text((W // 2, H // 2 - 55), f"SCENE  {scene_num}", font=fnt_big,
                  fill="white", anchor="mm",
                  stroke_width=3, stroke_fill="black")

        # Caption
        if caption:
            draw.text((W // 2, H // 2 + 45), caption, font=fnt_small,
                      fill="white", anchor="mm",
                      stroke_width=2, stroke_fill="black")

        # Progress dots
        dot_spacing = 22
        dot_r       = 7
        total_w     = (total_scenes - 1) * dot_spacing
        start_x     = (W - total_w) // 2
        for i in range(total_scenes):
            cx  = start_x + i * dot_spacing
            cy  = H - 35
            col = (255, 255, 255) if i == scene_num - 1 else (100, 100, 100)
            draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=col)

        img.save(output_path, "PNG")

    except ImportError:
        logger.warning("Pillow not installed — generating minimal solid-color PNG")
        _minimal_png(output_path, scene_num, total_scenes)

    return output_path


def _minimal_png(output_path: str, scene_num: int, total_scenes: int) -> None:
    """
    Pure-stdlib fallback: write a 64×36 solid-colour PNG.
    Used only when Pillow is unavailable.
    """
    _PALETTE = [
        (41, 128, 185), (39, 174, 96), (231, 76, 60),
        (155, 89, 182), (230, 126, 34), (26, 188, 156),
    ]
    r, g, b = _PALETTE[(scene_num - 1) % len(_PALETTE)]
    W, H    = 64, 36

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b""
    for _ in range(H):
        raw += b"\x00" + bytes([r, g, b] * W)

    png  = b"\x89PNG\r\n\x1a\n"
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw))
    png += _chunk(b"IEND", b"")
    Path(output_path).write_bytes(png)
