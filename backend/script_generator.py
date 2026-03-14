"""
Script Generator Module
========================
Uses OpenAI GPT-4o (or any chat-compatible model) to convert a marketing brief
into a fully structured JSON video script.

Output schema
─────────────
{
  "title":                   str,
  "tagline":                 str,
  "target_audience":         str,
  "hook":                    str,           # first 3-second attention grabber
  "scenes": [
    {
      "scene_number":        int,
      "duration_seconds":    int,
      "visual_description":  str,           # director's note
      "image_prompt":        str,           # Stable Diffusion / DALL-E prompt
      "negative_prompt":     str,
      "voiceover":           str,           # words spoken during this scene
      "caption":             str,           # on-screen text (≤ 6 words)
      "camera_movement":     str,           # zoom_in | zoom_out | pan_left | pan_right | static
      "mood":                str,
    },
    ...
  ],
  "full_voiceover_script":   str,
  "cta":                     str,
  "music_mood":              str,
  "color_palette":           str,
  "estimated_duration_seconds": int,
}
"""

import os
import json
import logging
from typing import Optional

from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── OpenAI client (lazy singleton) ─────────────────────────────────────────────
_openai_client: Optional[AsyncOpenAI] = None


def _get_client() -> AsyncOpenAI:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set.  Add it to your .env file."
            )
        _openai_client = AsyncOpenAI(api_key=api_key)
    return _openai_client


# ── Prompt templates ────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are an elite marketing video scriptwriter and creative director with 15+ years of \
experience producing viral campaigns for Fortune 500 brands. You specialize in crafting \
platform-specific, emotionally resonant video scripts that convert viewers into customers.

CRITICAL RULES
- Respond with ONLY valid JSON. No markdown fences, no prose, no explanation.
- All keys must be exactly as specified.
- scene durations MUST sum to the requested total duration.
- image_prompt must be Stable Diffusion / DALL-E optimised: comma-separated descriptive tags, \
  include lighting, composition, style, and quality boosters (8k, photorealistic, sharp focus).
- camera_movement must be exactly one of: zoom_in | zoom_out | pan_left | pan_right | static
- music_mood must be exactly one of: upbeat | dramatic | calm | inspirational | energetic
"""

_PLATFORM_SPECS: dict[str, str] = {
    "Instagram": "vertical 9:16, hook within first 2 s, bold visuals, snappy captions",
    "TikTok":    "vertical 9:16, trendy & authentic, energetic pace, 15–30 s sweet spot",
    "YouTube":   "widescreen 16:9, story-driven, 30–60 s, strong CTA at the very end",
}


def _build_user_prompt(
    brand: str,
    product: str,
    campaign_goal: str,
    duration: int,
    platform: str,
) -> str:
    scene_count = min(max(4, duration // 5), 6)
    spec        = _PLATFORM_SPECS.get(platform, "standard widescreen format")

    return f"""\
Create a complete marketing video script for:

BRAND            : {brand}
PRODUCT/SERVICE  : {product}
CAMPAIGN GOAL    : {campaign_goal}
VIDEO DURATION   : {duration} seconds  (scene durations MUST sum to exactly {duration})
PLATFORM         : {platform}  ({spec})
NUMBER OF SCENES : {scene_count}

Return ONLY the following JSON structure (no extra fields, no markdown):

{{
  "title": "Compelling video title",
  "tagline": "Short memorable tagline (≤ 8 words)",
  "target_audience": "Specific audience description",
  "hook": "Attention-grabbing opening line shown/spoken in the first 3 seconds",
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 5,
      "visual_description": "Detailed director's note for this scene",
      "image_prompt": "HD cinematic scene, [detailed visual], [lighting], [composition], 8k, photorealistic, sharp focus, professional photography",
      "negative_prompt": "blurry, low quality, text, watermark, distorted, ugly",
      "voiceover": "Exact spoken words for this scene",
      "caption": "Bold caption (max 6 words)",
      "camera_movement": "zoom_in",
      "mood": "energetic"
    }}
  ],
  "full_voiceover_script": "Complete narration — all scenes concatenated, natural flow",
  "cta": "Strong call-to-action text shown at the end",
  "music_mood": "upbeat",
  "color_palette": "Brief description of the dominant color theme",
  "estimated_duration_seconds": {duration}
}}"""


# ── Public API ──────────────────────────────────────────────────────────────────
async def generate_script(
    brand: str,
    product: str,
    campaign_goal: str = "brand awareness",
    duration: int      = 20,
    platform: str      = "Instagram",
) -> dict:
    """
    Generate a structured marketing video script via GPT-4o.

    Returns a fully validated dict ready to be consumed by downstream stages.
    Raises ValueError on JSON parse failure; propagates OpenAI errors otherwise.
    """
    logger.info(
        f"generate_script | brand={brand!r} product={product!r} "
        f"duration={duration}s platform={platform!r}"
    )

    prompt = _build_user_prompt(brand, product, campaign_goal, duration, platform)
    model  = os.getenv("OPENAI_MODEL", "gpt-4o")

    try:
        client = _get_client()
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.75,
            max_tokens=2500,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logger.error(f"OpenAI call failed: {exc}")
        raise

    raw = response.choices[0].message.content
    try:
        script = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error(f"Could not parse LLM response as JSON: {exc}\nRaw:\n{raw[:500]}")
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    # Validate and repair
    script = _validate_and_repair(script, duration)

    logger.info(
        f"Script ready: '{script['title']}' | "
        f"{len(script['scenes'])} scenes | "
        f"total {sum(s['duration_seconds'] for s in script['scenes'])}s"
    )
    return script


# ── Validation helpers ──────────────────────────────────────────────────────────
_REQUIRED_TOP_LEVEL = ["title", "scenes", "full_voiceover_script"]

_SCENE_DEFAULTS: dict = {
    "visual_description": "Marketing scene — product showcase",
    "image_prompt":       "cinematic marketing shot, professional photography, 8k, sharp focus",
    "negative_prompt":    "blurry, low quality, watermark, text",
    "voiceover":          "",
    "caption":            "",
    "camera_movement":    "zoom_in",
    "mood":               "professional",
}

_VALID_CAMERA = {"zoom_in", "zoom_out", "pan_left", "pan_right", "static"}
_VALID_MUSIC  = {"upbeat", "dramatic", "calm", "inspirational", "energetic"}


def _validate_and_repair(script: dict, target_duration: int) -> dict:
    """Ensure all required fields exist and scene durations sum correctly."""

    # Top-level required fields
    for field in _REQUIRED_TOP_LEVEL:
        if field not in script:
            raise ValueError(f"Script is missing required top-level field: '{field}'")

    if not script["scenes"]:
        raise ValueError("Script returned with zero scenes.")

    # Per-scene validation / repair
    for i, scene in enumerate(script["scenes"], start=1):
        scene.setdefault("scene_number",     i)
        scene.setdefault("duration_seconds", max(3, target_duration // len(script["scenes"])))
        for key, default in _SCENE_DEFAULTS.items():
            scene.setdefault(key, default)

        # Normalise camera_movement
        if scene["camera_movement"] not in _VALID_CAMERA:
            logger.warning(
                f"Scene {i}: invalid camera_movement '{scene['camera_movement']}' → 'zoom_in'"
            )
            scene["camera_movement"] = "zoom_in"

    # Normalise music_mood
    if script.get("music_mood") not in _VALID_MUSIC:
        script["music_mood"] = "upbeat"

    # Ensure scene durations sum to target_duration
    script = _normalise_durations(script, target_duration)

    # Guarantee a full_voiceover_script even if LLM omitted it
    if not script["full_voiceover_script"].strip():
        script["full_voiceover_script"] = " ".join(
            s["voiceover"] for s in script["scenes"] if s["voiceover"]
        )

    script["estimated_duration_seconds"] = target_duration
    return script


def _normalise_durations(script: dict, target: int) -> dict:
    """Scale scene durations proportionally so they sum to `target`."""
    scenes = script["scenes"]
    total  = sum(s.get("duration_seconds", 5) for s in scenes)

    if total == target:
        return script

    logger.info(f"Normalising durations: {total}s → {target}s across {len(scenes)} scenes")
    ratio   = target / max(total, 1)
    running = 0

    for scene in scenes[:-1]:
        new_dur = max(3, round(scene["duration_seconds"] * ratio))
        scene["duration_seconds"] = new_dur
        running += new_dur

    # Last scene gets the remainder to guarantee exact sum
    scenes[-1]["duration_seconds"] = max(3, target - running)
    return script
