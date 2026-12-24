import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from faster_whisper import WhisperModel

from editor.broll import fetch_broll_clips, plan_broll_slots
from editor.face_track import reframe_and_zoom_video


def run_cmd(cmd: list[str], cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )


def probe_video(video_path: str) -> dict:
    res = run_cmd([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", video_path
    ])
    data = json.loads(res.stdout)
    v_stream = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if not v_stream:
        raise ValueError("No video stream found in uploaded file.")
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "duration": float(data["format"]["duration"]),
        "has_audio": a_stream is not None,
    }


def detect_speech_segments(
    video_path: str,
    duration: float,
    noise_db: int = -32,
    min_silence_dur: float = 0.38,
    pad: float = 0.09,
) -> list[tuple[float, float]]:
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_dur}",
            "-f", "null", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    log = proc.stderr
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", log)]

    if not starts:
        return [(0.0, duration)]

    raw_speech = []
    cursor = 0.0
    for i, s_start in enumerate(starts):
        if s_start > cursor:
            raw_speech.append((cursor, s_start))
        cursor = ends[i] if i < len(ends) else duration

    if len(starts) == len(ends) and cursor < duration:
        raw_speech.append((cursor, duration))

    if not raw_speech:
        return [(0.0, duration)]

    padded = [(max(0.0, s - pad), min(duration, e + pad)) for s, e in raw_speech]
    merged: list[tuple[float, float]] = []
    for s, e in padded:
        if e - s < 0.15:
            continue
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    return merged if merged else [(0.0, duration)]


def split_for_pacing(segments: list[tuple[float, float]], max_len: float = 4.0) -> list[tuple[float, float]]:
    out = []
    for s, e in segments:
        cur = s
        while e - cur > max_len:
            out.append((cur, cur + max_len))
            cur += max_len
        if e - cur >= 0.15:
            out.append((cur, e))
    return out


def fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    cs = cs_total % 100
    s_total = cs_total // 100
    s = s_total % 60
    m_total = s_total // 60
    m = m_total % 60
    h = m_total // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def transcribe_words(video_path: str, model_size: str, uppercase: bool) -> list[dict]:
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, _ = model.transcribe(video_path, word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            txt = w.word.strip().replace("{", "").replace("}", "")
            if uppercase:
                txt = txt.upper()
            if txt:
                words.append({"text": txt, "start": w.start, "end": w.end})
    return words


def write_ass_captions(
    words: list[dict],
    ass_path: str,
    width: int,
    height: int,
    highlight_bgr: str,
    position: str,
):
    chunks = []
    current = []
    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            char_len = sum(len(x["text"]) + 1 for x in current) + len(w["text"])
            if len(current) >= 3 or gap > 0.55 or char_len > 20:
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)

    font_size = max(36, int(min(width, height) * 0.072))
    outline = max(4, int(font_size * 0.09))
    shadow = max(2, int(font_size * 0.04))

    if position == "Center":
        alignment = 5
        margin_v = 0
    else:
        alignment = 2
        margin_v = int(height * (0.18 if height > width else 0.08))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Modern,Arial Black,{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},{alignment},40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for chunk in chunks:
        for i, active_w in enumerate(chunk):
            start_t = active_w["start"]
            if i + 1 < len(chunk) and (chunk[i + 1]["start"] - active_w["end"]) < 0.25:
                end_t = chunk[i + 1]["start"]
            else:
                end_t = active_w["end"]
            if end_t <= start_t + 0.02:
                end_t = start_t + 0.08

            styled_words = []
            for j, w in enumerate(chunk):
                if j == i:
                    styled_words.append(
                        f"{{\\c{highlight_bgr}\\fscx114\\fscy114}}{w['text']}{{\\c&HFFFFFF&\\fscx100\\fscy100}}"
                    )
                else:
                    styled_words.append(w["text"])

            events.append(
                f"Dialogue: 0,{fmt_ass_time(start_t)},{fmt_ass_time(end_t)},Modern,,0,0,0,,{' '.join(styled_words)}"
            )

    Path(ass_path).write_text(header + "\n".join(events), encoding="utf-8")


def run_edit_pipeline(
    input_path: str,
    output_path: str,
    settings: dict,
    bgm_path: str | None = None,
    custom_broll_paths: list[str] | None = None,
    update_cb=None,
) -> dict:
    def report(pct: int, msg: str):
        if update_cb:
            update_cb(pct, msg)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        report(5, "Inspecting source video...")
        info = probe_video(input_path)
        src_w, src_h = info["width"], info["height"]
        orig_dur = info["duration"]
        has_audio = info["has_audio"]

        vertical_9_16 = bool(settings.get("vertical_9_16", True))
        face_tracking = bool(settings.get("face_tracking", True))
        remove_silence = bool(settings.get("remove_silence", True))
        silence_db = int(settings.get("silence_db", -32))
        punch_zoom = bool(settings.get("punch_zoom", True))
        add_captions = bool(settings.get("add_captions", True))
        whisper_model = settings.get("whisper_model", "base")
        highlight_bgr = settings.get("highlight_bgr", "&H00FFFF&")
        uppercase_captions = bool(settings.get("uppercase_captions", True))
        caption_pos = settings.get("caption_pos", "Bottom")
        auto_broll = bool(settings.get("auto_broll", True))
        broll_provider = settings.get("broll_provider", "pexels")
        broll_max_clips = int(settings.get("broll_max_clips", 4))
        pexels_key = settings.get("pexels_api_key", "")
        pixabay_key = settings.get("pixabay_api_key", "")
        openai_key = settings.get("openai_api_key", "")
        bgm_volume = float(settings.get("bgm_volume", 0.16))

        # 1. Stage 1: Jump-Cut Dead Air at full resolution & normalize CFR 30fps
        if remove_silence and has_audio:
            report(12, "Detecting silence & building jump-cuts...")
            segments = detect_speech_segments(input_path, orig_dur, noise_db=silence_db)
        else:
            segments = [(0.0, orig_dur)]

        if punch_zoom and not remove_silence:
            segments = split_for_pacing(segments, max_len=4.0)

        seg_durations = [e - s for s, e in segments]
        edited_dur = sum(seg_durations)

        report(22, f"Cutting {len(segments)} clips & normalizing audio...")
        cut_stage = tmp / "cut_stage.mp4"
        even_w = src_w - (src_w % 2)
        even_h = src_h - (src_h % 2)

        filter_lines = []
        concat_inputs = []
        for idx, (s, e) in enumerate(segments):
            filter_lines.append(
                f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,"
                f"scale={even_w}:{even_h}:flags=lanczos,setsar=1,fps=30,format=yuv420p[v{idx}];"
            )
            concat_inputs.append(f"[v{idx}]")
            if has_audio:
                filter_lines.append(
                    f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,aresample=48000[a{idx}];"
                )
                concat_inputs.append(f"[a{idx}]")

        if has_audio:
            filter_lines.append(f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=1[vcat][acat];")
            filter_lines.append("[acat]loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
            maps = ["-map", "[vcat]", "-map", "[aout]"]
        else:
            filter_lines.append(f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0[vcat]")
            maps = ["-map", "[vcat]"]

        cut_script = tmp / "cut_filter.txt"
        cut_script.write_text("\n".join(filter_lines), encoding="utf-8")
        run_cmd([
            "ffmpeg", "-y", "-i", input_path,
            "-filter_complex_script", str(cut_script),
            *maps,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            str(cut_stage),
        ])

        # 2. Stage 2: Face-Tracking 9:16 Reframe + Face-Centered Punch-In Zooms
        tracked_stage = tmp / "tracked_stage.mp4"
        if vertical_9_16 or punch_zoom:
            report(38, "Tracking speaker face for dynamic 9:16 framing...")
            tw, th = reframe_and_zoom_video(
                input_video=str(cut_stage),
                output_video=str(tracked_stage),
                log_path=str(tmp / "track.log"),
                vertical_9_16=vertical_9_16,
                face_tracking=face_tracking,
                punch_zoom=punch_zoom,
                segment_durations=seg_durations,
                progress_cb=lambda p: report(38 + int(p * 0.20), f"Reframing & face tracking ({p}%)..."),
            )
        else:
            shutil.copy2(cut_stage, tracked_stage)
            tw, th = even_w, even_h

        # 3. Stage 3: Whisper Word Timestamps + B-Roll Planning & Fetch
        words = []
        if has_audio and (add_captions or auto_broll):
            report(62, f"Transcribing audio with Whisper ({whisper_model})...")
            words = transcribe_words(str(tracked_stage), whisper_model, uppercase_captions)

        ass_file = tmp / "captions.ass"
        has_subs = False
        if add_captions and words:
            report(72, "Styling word-by-word pop captions...")
            write_ass_captions(words, str(ass_file), tw, th, highlight_bgr, caption_pos)
            has_subs = True

        broll_clips = []
        if auto_broll:
            report(78, "Planning & fetching auto B-roll cutaways...")
            if words:
                slots = plan_broll_slots(words, edited_dur, max_clips=broll_max_clips, openai_api_key=openai_key)
            elif custom_broll_paths and edited_dur >= 5.0:
                slots = [{"start": 2.0, "end": min(4.8, edited_dur - 0.5), "query": "custom"}]
            else:
                slots = []

            if slots:
                broll_clips = fetch_broll_clips(
                    slots=slots,
                    work_dir=tmp,
                    provider=broll_provider,
                    vertical=(th > tw),
                    pexels_key=pexels_key,
                    pixabay_key=pixabay_key,
                    custom_broll_paths=custom_broll_paths,
                )

        # 4. Stage 4: Final Render (B-Roll Overlays -> Captions on Top -> BGM Auto-Duck)
        if not broll_clips and not has_subs and not bgm_path:
            report(95, "Finalizing web-optimized MP4...")
            run_cmd([
                "ffmpeg", "-y", "-i", str(tracked_stage),
                "-c", "copy", "-movflags", "+faststart", str(output_path)
            ])
        else:
            report(86, "Compositing B-roll, captions, and audio mix...")
            cmd_final = ["ffmpeg", "-y", "-i", tracked_stage.name]
            input_idx = 1
            fc_lines = []

           # Add B-roll inputs (supports both video clips & Ken Burns animated images)
            broll_tags = []
            for b_idx, b in enumerate(broll_clips):
                local_b = tmp / f"b_in_{b_idx}{Path(b['path']).suffix or '.mp4'}"
                if Path(b["path"]) != local_b:
                    shutil.copy2(b["path"], local_b)
                dur_b = b["end"] - b["start"]

                if b.get("media_type") == "image":
                    cmd_final.extend(["-i", local_b.name])
                    n_frames = max(1, int(round(dur_b * 30)))
                    fc_lines.append(
                        f"[{input_idx}:v]scale={tw*2}:{th*2}:force_original_aspect_ratio=increase,"
                        f"crop={tw*2}:{th*2},"
                        f"zoompan=z='min(zoom+0.0016,1.16)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                        f"d={n_frames}:s={tw}x{th}:fps=30,setsar=1,format=yuv420p,"
                        f"setpts=PTS-STARTPTS+{b['start']:.3f}/TB[b{b_idx}];"
                    )
                else:
                    cmd_final.extend(["-stream_loop", "-1", "-i", local_b.name])
                    fc_lines.append(
                        f"[{input_idx}:v]scale={tw}:{th}:force_original_aspect_ratio=increase,"
                        f"crop={tw}:{th},setsar=1,fps=30,format=yuv420p,"
                        f"trim=duration={dur_b:.3f},setpts=PTS-STARTPTS+{b['start']:.3f}/TB[b{b_idx}];"
                    )

                broll_tags.append((f"[b{b_idx}]", b["start"], b["end"]))
                input_idx += 1

            # Chain overlays onto [0:v]
            cur_v = "[0:v]"
            for b_idx, (tag, b_start, b_end) in enumerate(broll_tags):
                next_v = f"[ov{b_idx}]"
                fc_lines.append(
                    f"{cur_v}{tag}overlay=0:0:enable='between(t,{b_start:.3f},{b_end:.3f})':eof_action=pass{next_v};"
                )
                cur_v = next_v

            # Burn captions AFTER B-roll so text stays crisp on top of B-roll
            if has_subs:
                fc_lines.append(f"{cur_v}ass={ass_file.name}[vfinal];")
                v_map = "[vfinal]"
            else:
                v_map = cur_v if broll_tags else "0:v"

            # Background music mix with sidechain auto-ducking
            if bgm_path:
                bgm_local = tmp / f"bgm{Path(bgm_path).suffix}"
                shutil.copy2(bgm_path, bgm_local)
                cmd_final.extend(["-i", bgm_local.name])
                bgm_idx = input_idx
                if has_audio:
                    fc_lines.append(
                        f"[0:a]asplit=2[v_sc][v_mix];"
                        f"[{bgm_idx}:a]aloop=loop=-1:size=2e+09,volume={bgm_volume:.2f}[bgm];"
                        f"[bgm][v_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=250[ducked];"
                        f"[v_mix][ducked]amix=inputs=2:duration=first:normalize=0[afinal]"
                    )
                else:
                    fc_lines.append(f"[{bgm_idx}:a]aloop=loop=-1:size=2e+09,volume={bgm_volume:.2f}[afinal]")
                a_map = "[afinal]"
            else:
                a_map = "0:a" if has_audio else None

            if fc_lines:
                # Strip trailing semicolon cleanly if last line ends with one
                script_text = "\n".join(fc_lines).rstrip().rstrip(";")
                final_script = tmp / "final_filter.txt"
                final_script.write_text(script_text, encoding="utf-8")
                cmd_final.extend(["-filter_complex_script", final_script.name])

            cmd_final.extend(["-map", v_map])
            if a_map:
                cmd_final.extend(["-map", a_map])
            if bgm_path and not has_audio:
                cmd_final.append("-shortest")

            needs_video_encode = bool(broll_tags or has_subs)
            cmd_final.extend(["-c:v", "libx264" if needs_video_encode else "copy"])
            if needs_video_encode:
                cmd_final.extend(["-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p"])
            if a_map:
                cmd_final.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd_final.extend(["-movflags", "+faststart", str(output_path)])

            run_cmd(cmd_final, cwd=str(tmp))

        report(100, "Edit complete!")
        return {
            "original_duration": round(orig_dur, 1),
            "edited_duration": round(edited_dur, 1),
            "time_saved": round(max(0.0, orig_dur - edited_dur), 1),
            "jump_cuts": len(segments),
            "resolution": f"{tw}x{th}",
            "broll_insertions": [
                {"start": b["start"], "end": b["end"], "query": b["query"], "source": b["source"]}
                for b in broll_clips
            ],
            "transcript_preview": " ".join(w["text"] for w in words[:45]),
        }
