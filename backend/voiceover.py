"""
Voiceover Generator Module
===========================
Converts the video script's narration text into an MP3 audio file.

Provider priority
─────────────────
  1. OpenAI TTS  (tts-1 or tts-1-hd)
     — fastest, best quality, ~$0.015 / 1 000 chars for tts-1-hd
     — auto-splits text > 4 096 chars into chunks and concatenates

  2. ElevenLabs  (optional)
     — set ELEVENLABS_API_KEY and optionally ELEVENLABS_VOICE_ID

  3. Silent audio fallback
     — generates a silent MP3 of the correct duration via FFmpeg
     — ensures the pipeline never breaks even when no TTS key is configured

Voice selection (OpenAI TTS voices)
────────────────────────────────────
  alloy  — neutral
  echo   — natural male
  fable  — energetic storyteller
  onyx   — deep authoritative male
  nova   — warm engaging female  ← default
  shimmer— gentle female

Platform → default voice mapping
  TikTok    → nova    (youthful, energetic)
  Instagram → nova    (warm, engaging)
  YouTube   → onyx    (authoritative, professional)

Output: assets/audio/job_{job_id}/voiceover.mp3
"""

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# ── Voice mapping ───────────────────────────────────────────────────────────────
_PLATFORM_VOICE: dict[str, str] = {
    "TikTok":    "nova",
    "Instagram": "nova",
    "YouTube":   "onyx",
}
_DEFAULT_VOICE = "nova"

# OpenAI TTS character limit per API request
_OAI_CHAR_LIMIT = 4096


# ── Public API ──────────────────────────────────────────────────────────────────
async def generate_voiceover(
    script: dict,
    job_id: str,
    platform: Optional[str] = None,
    voice: Optional[str]    = None,
    assets_dir: str         = "assets",
) -> str:
    """
    Generate narration audio for the full voiceover script.

    Returns the path to the saved .mp3 file.
    Never raises — falls back to silent audio if all TTS providers fail.
    """
    audio_dir = Path(assets_dir) / "audio" / f"job_{job_id}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(audio_dir / "voiceover.mp3")

    text = script.get("full_voiceover_script", "").strip()
    if not text:
        logger.warning("Script has no voiceover text — generating silent audio")
        return await _silent_audio(output_path, script.get("estimated_duration_seconds", 20))

    selected_voice = voice or _PLATFORM_VOICE.get(platform or "", _DEFAULT_VOICE)
    logger.info(
        f"Voiceover | provider=auto | voice={selected_voice} | "
        f"{len(text)} chars | platform={platform}"
    )

    # ── Try OpenAI TTS ──────────────────────────────────────────────────────────
    if os.getenv("OPENAI_API_KEY"):
        try:
            await _openai_tts(text, output_path, selected_voice)
            logger.info(f"  ✓ Voiceover via OpenAI TTS  →  {output_path}")
            return output_path
        except Exception as exc:
            logger.warning(f"  OpenAI TTS failed: {exc} — trying ElevenLabs")

    # ── Try ElevenLabs ──────────────────────────────────────────────────────────
    if os.getenv("ELEVENLABS_API_KEY"):
        try:
            await _elevenlabs_tts(text, output_path)
            logger.info(f"  ✓ Voiceover via ElevenLabs  →  {output_path}")
            return output_path
        except Exception as exc:
            logger.warning(f"  ElevenLabs TTS failed: {exc} — falling back to silent audio")

    # ── Silent fallback ─────────────────────────────────────────────────────────
    logger.warning("  No TTS provider available — using silent audio placeholder")
    return await _silent_audio(output_path, script.get("estimated_duration_seconds", 20))


# ── OpenAI TTS ──────────────────────────────────────────────────────────────────
async def _openai_tts(text: str, output_path: str, voice: str) -> None:
    """Call OpenAI TTS API; handles long text by chunking."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model  = os.getenv("TTS_MODEL",  "tts-1-hd")
    speed  = float(os.getenv("TTS_SPEED", "1.0"))

    if len(text) <= _OAI_CHAR_LIMIT:
        response = await client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            response_format="mp3",
            speed=speed,
        )
        response.stream_to_file(output_path)
    else:
        logger.info(f"  Text length {len(text)} > {_OAI_CHAR_LIMIT} — chunking")
        await _openai_tts_chunked(text, output_path, voice, model, speed, client)


async def _openai_tts_chunked(
    text: str,
    output_path: str,
    voice: str,
    model: str,
    speed: float,
    client,
) -> None:
    """Split long text at sentence boundaries, generate chunks, concatenate."""
    chunks      = _split_at_sentences(text, _OAI_CHAR_LIMIT - 100)
    chunk_paths = []

    for i, chunk in enumerate(chunks):
        chunk_path = output_path.replace(".mp3", f"_chunk{i}.mp3")
        response   = await client.audio.speech.create(
            model=model, voice=voice, input=chunk,
            response_format="mp3", speed=speed,
        )
        response.stream_to_file(chunk_path)
        chunk_paths.append(chunk_path)

    await _concat_audio_files(chunk_paths, output_path)

    # Cleanup temporary chunk files
    for p in chunk_paths:
        Path(p).unlink(missing_ok=True)


# ── ElevenLabs TTS ──────────────────────────────────────────────────────────────
async def _elevenlabs_tts(text: str, output_path: str) -> None:
    """Call ElevenLabs v1 text-to-speech endpoint."""
    import httpx

    api_key  = os.getenv("ELEVENLABS_API_KEY")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel
    url      = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

    headers = {
        "Accept":       "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key":   api_key,
    }
    payload = {
        "text":          text[:5000],
        "model_id":      "eleven_monolingual_v1",
        "voice_settings": {"stability": 0.50, "similarity_boost": 0.75},
    }

    async with httpx.AsyncClient(timeout=90.0) as http:
        resp = await http.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        Path(output_path).write_bytes(resp.content)


# ── Silent audio fallback ───────────────────────────────────────────────────────
async def _silent_audio(output_path: str, duration: int = 20) -> str:
    """Generate a silent MP3 of the specified duration using FFmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-f",   "lavfi",
        "-i",   f"anullsrc=channel_layout=stereo:sample_rate=44100",
        "-t",   str(max(1, duration)),
        "-c:a", "libmp3lame",
        "-q:a", "2",
        output_path,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.communicate()

    if not Path(output_path).exists():
        # Absolute last resort — write a tiny valid MP3 header
        Path(output_path).write_bytes(b"\xff\xfb\x90\x00" * 500)

    logger.info(f"  ✓ Silent audio ({duration}s)  →  {output_path}")
    return output_path


# ── Audio concat via FFmpeg ─────────────────────────────────────────────────────
async def _concat_audio_files(chunk_paths: List[str], output_path: str) -> None:
    """Concatenate multiple MP3 chunks into a single file using FFmpeg."""
    list_file = output_path.replace(".mp3", "_chunks.txt")
    with open(list_file, "w") as f:
        for p in chunk_paths:
            f.write(f"file '{Path(p).absolute()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f",      "concat",
        "-safe",   "0",
        "-i",      list_file,
        "-c:a",    "copy",
        output_path,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.communicate()
    Path(list_file).unlink(missing_ok=True)


# ── Text splitting utility ──────────────────────────────────────────────────────
def _split_at_sentences(text: str, max_chars: int) -> List[str]:
    """
    Split text into chunks of ≤ max_chars characters, breaking at sentence
    boundaries (. ! ?) where possible.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]
