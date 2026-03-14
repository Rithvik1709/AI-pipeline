"""
AI Marketing Video Generator — Streamlit Frontend
==================================================
Interactive web UI for the video generation pipeline.

Run with:
    streamlit run frontend/app.py

Requires the FastAPI backend to be running on http://localhost:8000
(or set the API_BASE_URL environment variable to change the address).
"""

import os
import time
import threading
from typing import Optional

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ── Page setup ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "AI Marketing Video Generator",
    page_icon  = "🎬",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] { background: #0b1220; }
[data-testid="stSidebar"]          { background: #0f172a; }

/* content breathing room */
.block-container {
    max-width: 1100px;
    padding-top: 1.8rem;
    padding-bottom: 2rem;
}

/* cleaner input fields */
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border: 1px solid #27364f !important;
    background: #0f172a !important;
}

/* ── Hero title ── */
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #c4b5fd, #7dd3fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    letter-spacing: -0.6px;
    margin-bottom: 0.15rem;
}
.hero-sub {
    text-align: center;
    color: #9ca3af;
    font-size: 0.98rem;
    margin-bottom: 1.4rem;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.92rem;
    font-weight: 700;
    color: #a5b4fc;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.55rem;
}

/* ── Generic card ── */
.clean-card {
    background: #0f172a;
    border: 1px solid #27364f;
    border-radius: 12px;
    padding: 0.8rem 1rem;
}

/* ── Progress bar accent ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #8b5cf6, #3b82f6) !important;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #0f172a;
    border: 1px solid #27364f;
    border-radius: 10px;
    padding: 0.6rem;
}

/* subtle separators */
hr {
    border-color: #22314a !important;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────────
def render_sidebar() -> str:
    """Render the sidebar and return the selected example key (or 'None')."""
    with st.sidebar:
        st.markdown("## 🎬 AI Video Generator")
        st.markdown(f"<small style='color:#64748b'>API: {API_BASE_URL}</small>", unsafe_allow_html=True)
        st.divider()

        # Health check
        if st.button("🩺 Check API Health", use_container_width=True):
            _check_api_health()

        st.divider()

        # Pipeline steps
        st.markdown("**🔄 Pipeline steps**")
        st.caption(
            "1) GPT-4o script\n"
            "2) Storyboard images\n"
            "3) FFmpeg motion clips\n"
            "4) Voiceover narration\n"
            "5) Final render + captions"
        )

        st.divider()

        # Example briefs
        st.markdown("**💡 Load an example**")
        examples = {
            "None": {},
            "PhonePe — UPI Cashback": {
                "brand":         "PhonePe",
                "product":       "UPI cashback rewards",
                "campaign_goal": "Drive app installs and increase cashback usage",
                "duration":      20,
                "platform":      "Instagram",
                "style":         "vibrant",
            },
            "Nike — Air Zoom": {
                "brand":         "Nike",
                "product":       "Air Zoom Pegasus running shoes",
                "campaign_goal": "Inspire everyday runners to push their limits",
                "duration":      30,
                "platform":      "YouTube",
                "style":         "cinematic",
            },
            "Swiggy — Instamart": {
                "brand":         "Swiggy",
                "product":       "10-minute grocery delivery",
                "campaign_goal": "Increase first-time Instamart orders",
                "duration":      15,
                "platform":      "TikTok",
                "style":         "vibrant",
            },
            "Apple — MacBook Pro": {
                "brand":         "Apple",
                "product":       "MacBook Pro M4",
                "campaign_goal": "Showcase pro-level performance for creators",
                "duration":      30,
                "platform":      "YouTube",
                "style":         "minimal",
            },
        }

        selected = st.selectbox("Example brief", list(examples.keys()), label_visibility="collapsed")
        return selected, examples.get(selected, {})


def _check_api_health():
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if r.status_code == 200:
            data = r.json()
            st.success(f"✅ API healthy  |  Key configured: {'✓' if data.get('openai_key_configured') else '✗'}")
        else:
            st.error(f"API returned HTTP {r.status_code}")
    except requests.ConnectionError:
        st.error("❌ Cannot reach API — is the backend running?")
    except Exception as exc:
        st.error(f"❌ {exc}")


# ── Input Form ───────────────────────────────────────────────────────────────────
def render_form(example: dict) -> Optional[dict]:
    """
    Render the marketing brief input form.
    Returns a payload dict if the Generate button was clicked, else None.
    """
    st.markdown('<p class="hero-title">🎬 AI Marketing Video Generator</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Transform your marketing brief into a professional video in under 3 minutes</p>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<p class="section-header">📋 Marketing Brief</p>', unsafe_allow_html=True)

        brand = st.text_input(
            "🏢 Brand Name *",
            value=example.get("brand", ""),
            placeholder="e.g. PhonePe, Nike, Apple",
        )
        product = st.text_input(
            "📦 Product / Service *",
            value=example.get("product", ""),
            placeholder="e.g. UPI cashback, running shoes",
        )
        campaign_goal = st.text_area(
            "🎯 Campaign Goal",
            value=example.get("campaign_goal", ""),
            placeholder="e.g. Drive app installs and increase cashback usage",
            height=80,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            platform_opts = ["Instagram", "TikTok", "YouTube"]
            platform = st.selectbox(
                "📱 Platform",
                platform_opts,
                index=platform_opts.index(example.get("platform", "Instagram")),
            )
        with c2:
            duration = st.slider("⏱ Duration (s)", 10, 60, example.get("duration", 20), 5)
        with c3:
            style_opts = ["cinematic", "vibrant", "minimal", "corporate"]
            style = st.selectbox(
                "🎨 Style",
                style_opts,
                index=style_opts.index(example.get("style", "cinematic")),
            )

        clicked = st.button(
            "🚀  Generate Video",
            type="primary",
            disabled=not (brand.strip() and product.strip()),
            use_container_width=True,
        )

    with right:
        st.markdown('<p class="section-header">📡 Request Preview</p>', unsafe_allow_html=True)
        payload = {
            "brand":         brand or "…",
            "product":       product or "…",
            "campaign_goal": campaign_goal or "brand awareness",
            "duration":      duration,
            "platform":      platform,
            "style":         style,
        }
        with st.expander("View request JSON", expanded=False):
            st.json(payload, expanded=True)

        st.markdown("---")
        st.markdown("**⏳ Estimated time**")
        est = "~45 s" if os.getenv("OPENAI_API_KEY") else "~20 s (placeholder mode)"
        st.info(f"DALL-E images + TTS: {est}")

    if clicked:
        if not brand.strip() or not product.strip():
            st.error("⚠️ Brand Name and Product/Service are required.")
            return None
        return payload
    return None


# ── Pipeline Runner ──────────────────────────────────────────────────────────────
_STEP_MESSAGES = [
    (0.05, "🚀 Sending brief to backend…"),
    (0.15, "📝 GPT-4o writing your script…"),
    (0.35, "🎨 Generating storyboard images…"),
    (0.55, "🎬 Creating video clips (FFmpeg)…"),
    (0.72, "🎙️ Generating voiceover narration…"),
    (0.88, "✂️ Assembling final video…"),
    (0.97, "🌈 Applying color grade…"),
]


def run_pipeline(payload: dict) -> None:
    """
    Call the backend API in a background thread while animating progress.
    Displays results (video player + script details) on success.
    """
    st.divider()
    st.markdown("### ⚙️ Generating your video…")

    progress_bar = st.progress(0.0)
    status_box   = st.empty()
    status_box.info(_STEP_MESSAGES[0][1])

    holder = {"response": None, "error": None, "done": False}

    def _call():
        try:
            r = requests.post(
                f"{API_BASE_URL}/generate-video",
                json=payload,
                timeout=360,
            )
            holder["response"] = r
        except Exception as exc:
            holder["error"] = str(exc)
        finally:
            holder["done"] = True

    t0     = time.time()
    thread = threading.Thread(target=_call, daemon=True)
    thread.start()

    step_idx = 0
    while not holder["done"]:
        elapsed = time.time() - t0
        # Advance step roughly every N seconds
        if step_idx < len(_STEP_MESSAGES) - 1:
            next_prog = _STEP_MESSAGES[step_idx + 1][0]
            # Move forward if enough time has passed (~25 s per 0.10 progress)
            if elapsed > (next_prog / 0.10) * 3:
                step_idx += 1
        prog, msg = _STEP_MESSAGES[step_idx]
        progress_bar.progress(prog)
        status_box.info(msg)
        time.sleep(1.2)

    thread.join()
    elapsed = time.time() - t0
    progress_bar.progress(1.0)

    if holder["error"]:
        status_box.error(f"❌ Request failed: {holder['error']}")
        st.error(
            "Could not reach the backend.  "
            f"Make sure it is running on **{API_BASE_URL}**.\n\n"
            "```bash\ncd backend && python main.py\n```"
        )
        return

    resp = holder["response"]
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text)
        status_box.error(f"❌ API error {resp.status_code}")
        st.error(f"**Backend error:** {detail}")
        return

    status_box.success(f"✅ Video ready in {elapsed:.0f} s!")
    data = resp.json()
    _render_results(data, elapsed)


# ── Results Display ──────────────────────────────────────────────────────────────
def _render_results(data: dict, elapsed: float) -> None:
    """Display the finished video + full script breakdown."""
    script = data.get("script", {})
    scenes = script.get("scenes", [])
    total_dur = sum(s.get("duration_seconds", 5) for s in scenes)

    st.divider()
    st.markdown("## 🎉 Your Marketing Video is Ready!")

    # Metric row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("🆔 Job ID",      data.get("job_id", "—"))
    m2.metric("⏱ Gen Time",     f"{elapsed:.0f} s")
    m3.metric("🎬 Scenes",       len(scenes))
    m4.metric("⏰ Video Length", f"{total_dur} s")
    m5.metric("📱 Platform",     script.get("platform", data.get("script", {}).get("platform", "—")))

    st.divider()

    vid_col, info_col = st.columns([2, 1], gap="large")

    # ── Video player ─────────────────────────────────────────────────────────────
    with vid_col:
        st.markdown("### 🎬 Final Video")
        video_url = f"{API_BASE_URL}{data.get('download_url', '')}"
        try:
            vresp = requests.get(video_url, timeout=30)
            if vresp.status_code == 200:
                st.video(vresp.content)
                st.download_button(
                    label     = "⬇️  Download MP4",
                    data      = vresp.content,
                    file_name = f"ad_{data.get('job_id', 'output')}.mp4",
                    mime      = "video/mp4",
                    use_container_width = True,
                )
            else:
                st.warning(f"Preview unavailable (HTTP {vresp.status_code}).  "
                           f"[Direct link]({video_url})")
        except Exception as exc:
            st.warning(f"Could not load preview: {exc}")
            st.markdown(f"[📥 Download video]({video_url})")

    # ── Script summary ────────────────────────────────────────────────────────────
    with info_col:
        st.markdown("### 📋 Script Details")
        st.markdown(f"**Title:** {script.get('title', '—')}")
        st.markdown(f"**Tagline:** *{script.get('tagline', '—')}*")
        st.markdown(f"**CTA:** `{script.get('cta', '—')}`")
        st.markdown(f"**Audience:** {script.get('target_audience', '—')}")
        st.markdown(f"**Music mood:** {script.get('music_mood', '—').capitalize()}")
        st.markdown(f"**Colour palette:** {script.get('color_palette', '—')}")
        st.markdown(f"**Hook:** *{script.get('hook', '—')}*")

    # ── Scene breakdown ───────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 🎭 Scene Breakdown")
    for scene in scenes:
        sn  = scene.get("scene_number", "?")
        dur = scene.get("duration_seconds", "?")
        cap = scene.get("caption", "—")
        cam = scene.get("camera_movement", "—")

        with st.expander(f"Scene {sn}  ·  {dur}s  ·  {cap}  [{cam}]"):
            ca, cb = st.columns(2)
            with ca:
                st.markdown("**🎥 Visual direction**")
                st.write(scene.get("visual_description", "—"))
                st.markdown("**📷 Camera movement**")
                st.code(cam, language=None)
                st.markdown("**🖼️ Image prompt**")
                st.caption((scene.get("image_prompt") or "—")[:250] + ("…" if len(scene.get("image_prompt","")) > 250 else ""))
            with cb:
                st.markdown("**🎙️ Voiceover**")
                st.write(scene.get("voiceover", "—"))
                st.markdown("**💬 On-screen caption**")
                st.info(cap)
                st.markdown("**🎭 Mood**")
                st.write(scene.get("mood", "—"))

    # ── Full voiceover ─────────────────────────────────────────────────────────
    with st.expander("📜 Full Voiceover Script"):
        st.write(script.get("full_voiceover_script", "—"))

    # ── Raw JSON ───────────────────────────────────────────────────────────────
    with st.expander("🔧 Raw API Response (JSON)", expanded=False):
        st.json(data)


# ── Entry point ──────────────────────────────────────────────────────────────────
def main():
    selected_name, example = render_sidebar()
    payload = render_form(example)
    if payload:
        run_pipeline(payload)


if __name__ == "__main__":
    main()
