import os
import tempfile
from pathlib import Path

import streamlit as st
from editor.pipeline import run_edit_pipeline

st.set_page_config(page_title="AutoCut AI Studio", page_icon="✂️", layout="wide")
st.title("✂️ AutoCut Studio — AI Video Editor")
st.caption("Face-tracking 9:16 framing, dead-air jump-cuts, auto B-roll cutaways & animated captions.")

col1, col2 = st.columns([1.1, 1])

with col1:
    video_file = st.file_uploader("Upload Raw Video", type=["mp4", "mov", "mkv", "webm"])
    bgm_file = st.file_uploader("Optional Background Music", type=["mp3", "wav", "m4a"])
    broll_files = st.file_uploader(
        "Optional Custom B-Roll Clips", type=["mp4", "mov"], accept_multiple_files=True
    )

with col2:
    st.subheader("Modern Edit Settings")
    vertical_9_16 = st.toggle("9:16 Vertical Export (Reels / Shorts / TikTok)", value=True)
    face_tracking = st.toggle("Smart Face-Tracking Framing", value=True)
    remove_silence = st.toggle("Auto Jump-Cuts (Remove Dead Air)", value=True)
    punch_zoom = st.toggle("Face-Centered Punch-In Zooms", value=True)
    add_captions = st.toggle("Word-by-Word Pop Captions", value=True)
    auto_broll = st.toggle("Auto B-Roll Cutaways", value=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        color_name = st.selectbox("Highlight Color", ["Yellow", "Neon Green", "Cyan", "Orange"])
        color_map = {
            "Yellow": "&H00FFFF&",
            "Neon Green": "&H55FF00&",
            "Cyan": "&HFFFF00&",
            "Orange": "&H0088FF&",
        }
    with c2:
        caption_pos = st.selectbox("Caption Position", ["Bottom", "Center"])
    with c3:
        # 'tiny' or 'base' keeps RAM safely within free cloud limits
        whisper_model = st.selectbox("Whisper Model", ["tiny", "base"], index=0)

    with st.expander("B-Roll Stock & Audio Settings"):
        broll_provider = st.selectbox(
    "B-Roll Source",
    ["free-no-key", "pixabay", "custom", "pexels"],
    help="free-no-key uses Internet Archive videos + Wikimedia Ken Burns photos with no API key.",
)
        broll_max_clips = st.slider("Max B-Roll Clips", 1, 8, 3)
        pexels_key = st.text_input("Pexels API Key (optional)", type="password")
        pixabay_key = st.text_input("Pixabay API Key (optional)", type="password")
        openai_key = st.text_input("OpenAI Key (optional smart queries)", type="password")
        silence_db = st.slider("Silence Threshold (dB)", -45, -20, -32)
        bgm_volume = st.slider("Background Music Volume", 0.05, 0.45, 0.16, step=0.02)

if video_file and st.button("✨ Auto-Edit Video", type="primary", use_container_width=True):
    with tempfile.TemporaryDirectory() as workdir:
        wdir = Path(workdir)
        in_path = wdir / f"source{Path(video_file.name).suffix or '.mp4'}"
        in_path.write_bytes(video_file.read())

        bgm_path = None
        if bgm_file:
            bgm_path = str(wdir / f"bgm{Path(bgm_file.name).suffix or '.mp3'}")
            Path(bgm_path).write_bytes(bgm_file.read())

        custom_broll_paths = []
        for idx, bf in enumerate(broll_files or []):
            bp = wdir / f"broll_{idx}{Path(bf.name).suffix or '.mp4'}"
            bp.write_bytes(bf.read())
            custom_broll_paths.append(str(bp))

        out_path = wdir / "final_edited.mp4"
        progress_bar = st.progress(0, text="Starting pipeline...")
        status_txt = st.empty()

        def update_cb(pct: int, msg: str):
            progress_bar.progress(min(100, max(0, pct)), text=msg)
            status_txt.caption(msg)

        settings = {
            "vertical_9_16": vertical_9_16,
            "face_tracking": face_tracking,
            "remove_silence": remove_silence,
            "silence_db": silence_db,
            "punch_zoom": punch_zoom,
            "add_captions": add_captions,
            "whisper_model": whisper_model,
            "highlight_bgr": color_map[color_name],
            "uppercase_captions": True,
            "caption_pos": caption_pos,
            "auto_broll": auto_broll,
            "broll_provider": broll_provider,
            "broll_max_clips": broll_max_clips,
            "pexels_api_key": pexels_key or st.secrets.get("PEXELS_API_KEY", os.getenv("PEXELS_API_KEY", "")),
            "pixabay_api_key": pixabay_key or st.secrets.get("PIXABAY_API_KEY", os.getenv("PIXABAY_API_KEY", "")),
            "openai_api_key": openai_key or st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", "")),
            "bgm_volume": bgm_volume,
        }

        try:
            summary = run_edit_pipeline(
                input_path=str(in_path),
                output_path=str(out_path),
                settings=settings,
                bgm_path=bgm_path,
                custom_broll_paths=custom_broll_paths,
                update_cb=update_cb,
            )
            edited_bytes = out_path.read_bytes()

            m1, m2, m3 = st.columns(3)
            m1.metric("Jump Cuts", summary["jump_cuts"])
            m2.metric("Dead Air Removed", f"{summary['time_saved']}s")
            m3.metric("B-Roll Clips", len(summary["broll_insertions"]))

            st.video(edited_bytes)
            st.download_button(
                "⬇️ Download Edited MP4",
                data=edited_bytes,
                file_name=f"autocut_{Path(video_file.name).stem}.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

def get_secret(key: str) -> str:
    try:
        return st.secrets.get(key, "") or os.getenv(key, "")
    except Exception:
        return os.getenv(key, "")
