# 🎬 AI Marketing Video Generator

> **Turn a 3-line marketing brief into a fully rendered video — automatically.**
>
> GPT-4o writes the script → AI generates storyboard images → FFmpeg builds clips → TTS narrates → FFmpeg assembles the final ad.

---

## ✨ Features

| Stage | Technology | Fallback |
|---|---|---|
| Script generation | OpenAI GPT-4o | — |
| Storyboard images | Stable Diffusion (GPU) | DALL-E 3 → Pillow placeholder |
| Video clips | FFmpeg Ken Burns effect | FFmpeg static |
| Voiceover | OpenAI TTS (tts-1-hd) | ElevenLabs → Silent audio |
| Final assembly | FFmpeg concat + captions + color grade | — |
| Frontend | Streamlit | — |

---

## 📂 Project Structure

```
AI-pipeline/
├── backend/
│   ├── main.py                  # FastAPI app — orchestrates all stages
│   ├── script_generator.py      # GPT-4o → structured JSON script
│   ├── storyboard_generator.py  # SD / DALL-E / Pillow images
│   ├── video_generator.py       # FFmpeg Ken Burns image → .mp4 clip
│   ├── voiceover.py             # OpenAI TTS / ElevenLabs / silent
│   └── render.py                # FFmpeg concat + captions + grade
│
├── frontend/
│   └── app.py                   # Streamlit UI
│
├── assets/
│   ├── images/                  # Per-job scene PNGs
│   ├── videos/                  # Per-job scene MP4 clips
│   ├── audio/                   # Per-job voiceover MP3
│   └── output/                  # ← Final final_ad_{job_id}.mp4
│
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1 — Prerequisites

| Tool | Install |
|---|---|
| Python 3.10+ | [python.org](https://python.org) |
| FFmpeg | `brew install ffmpeg` · `apt install ffmpeg` |
| Git | Optional |

### 2 — Clone & install

```bash
git clone <your-repo>
cd AI-pipeline

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 3 — Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

Minimum required variable:
```
OPENAI_API_KEY=sk-...
```

### 4 — Start the backend

```bash
cd backend
python main.py
# FastAPI running at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

### 5 — Start the frontend (new terminal)

```bash
cd frontend
streamlit run app.py
# Opens at http://localhost:8501
```

---

## 🔌 REST API Reference

### POST `/generate-video`

**Request body**

```json
{
  "brand":         "PhonePe",
  "product":       "UPI cashback",
  "campaign_goal": "Drive app installs and cashback awareness",
  "duration":      20,
  "platform":      "Instagram",
  "style":         "vibrant"
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `brand` | string | required | Brand name |
| `product` | string | required | Product or service |
| `campaign_goal` | string | `"brand awareness"` | Objective |
| `duration` | int (5–60) | `20` | Target video length in seconds |
| `platform` | string | `"Instagram"` | `Instagram` · `TikTok` · `YouTube` |
| `style` | string | `"cinematic"` | `cinematic` · `vibrant` · `minimal` · `corporate` |

**Response**

```json
{
  "job_id":       "A3F7BC12",
  "status":       "completed",
  "video_path":   "/abs/path/assets/output/final_ad_A3F7BC12.mp4",
  "download_url": "/assets/output/final_ad_A3F7BC12.mp4",
  "script": {
    "title":       "Pay Smart, Live More",
    "tagline":     "Cashback on every UPI payment",
    "scenes":      [...],
    "full_voiceover_script": "...",
    ...
  }
}
```

### GET `/health`

Returns service status and whether the OpenAI key is configured.

### GET `/download/{filename}`

Streams a generated video file.

---

## 🧪 Test with cURL

```bash
curl -X POST http://localhost:8000/generate-video \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "PhonePe",
    "product": "UPI cashback",
    "duration": 20,
    "platform": "Instagram"
  }' | python -m json.tool
```

---

## ⚙️ Configuration Reference

All settings live in `.env`.

### Image generation

| Variable | Default | Description |
|---|---|---|
| `USE_STABLE_DIFFUSION` | `false` | Set `true` to use local SD (GPU required) |
| `SD_MODEL_ID` | `runwayml/stable-diffusion-v1-5` | Any SD 1.5 compatible model |
| `SD_LORA_PATH` | _(empty)_ | Path to `.safetensors` LoRA for brand style |
| `SD_WIDTH` / `SD_HEIGHT` | `1280` / `720` | Output image resolution |
| `SD_STEPS` | `30` | Inference steps (higher = better, slower) |
| `SD_CFG_SCALE` | `7.5` | Guidance scale |

### Video

| Variable | Default | Description |
|---|---|---|
| `VIDEO_FPS` | `30` | Output frames per second |
| `VIDEO_WIDTH` / `VIDEO_HEIGHT` | `1280` / `720` | Resolution |
| `CAPTION_FONT_SIZE` | `42` | On-screen caption font size |

### TTS

| Variable | Default | Description |
|---|---|---|
| `TTS_MODEL` | `tts-1-hd` | `tts-1` (fast) or `tts-1-hd` (quality) |
| `TTS_SPEED` | `1.0` | Voice speed (0.25 – 4.0) |

---

## 🎨 Optional: Stable Diffusion + LoRA

For fully local, consistent brand imagery:

```bash
# 1. Install GPU dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate safetensors

# 2. Set in .env
USE_STABLE_DIFFUSION=true
SD_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0
SD_LORA_PATH=/path/to/your/brand_lora.safetensors
```

LoRA weights are applied after the base model loads, giving all scenes a
consistent visual style that matches your brand identity.

---

## 🐛 Troubleshooting

### `FFmpeg not found`
```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg

# Verify
ffmpeg -version
```

### `OpenAI API key not set`
Make sure `.env` contains `OPENAI_API_KEY=sk-...` and the backend was
restarted after you saved the file.

### `Storyboard images are placeholders`
This is expected when `OPENAI_API_KEY` is missing.  The pipeline still
completes successfully with coloured gradient placeholder images.

### Pipeline timeout in Streamlit
The default request timeout is 360 seconds.  If your machine is slow or
Stable Diffusion is loading a large model, increase `timeout=360` in
`frontend/app.py → run_pipeline()`.

---

## 📄 License

MIT — free to use and modify for personal and commercial projects.
