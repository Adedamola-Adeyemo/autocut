import os
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Silence verbose C++ MediaPipe logs
os.environ.setdefault("GLOG_minloglevel", "2")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
CACHE_MODEL_PATH = Path.home() / ".cache" / "autocut" / "blaze_face_short_range.tflite"


def _get_mediapipe_detector():
    """Initialize MediaPipe Tasks FaceDetector if available."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not CACHE_MODEL_PATH.exists():
            CACHE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, str(CACHE_MODEL_PATH))

        opts = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(CACHE_MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.45,
        )
        detector = vision.FaceDetector.create_from_options(opts)
        return ("mediapipe", mp, detector)
    except Exception:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        return ("opencv", None, cv2.CascadeClassifier(cascade_path))


def _detect_primary_face_center(frame_bgr: np.ndarray, backend_bundle) -> tuple[float, float] | None:
    """Return normalized (cx, cy) in [0, 1] of the largest detected face."""
    kind, mp, detector = backend_bundle
    h, w = frame_bgr.shape[:2]

    if kind == "mediapipe":
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        if not result.detections:
            return None
        best = max(
            result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
        )
        b = best.bounding_box
        cx = (b.origin_x + b.width * 0.5) / w
        cy = (b.origin_y + b.height * 0.45) / h  # Bias slightly upward for headroom
        return (float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0)))

    # OpenCV Haar Cascade fallback
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    cx = (x + fw * 0.5) / w
    cy = (y + fh * 0.45) / h
    return (float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0)))


def _smooth_track(
    raw_points: list[tuple[float, float] | None],
    alpha: float = 0.14,
    deadband: float = 0.025,
    snap_threshold: float = 0.24,
) -> list[tuple[float, float]]:
    """Apply deadband + EMA smoothing + instant shot-cut snapping."""
    smoothed: list[tuple[float, float]] = []
    cur_x, cur_y = 0.5, 0.45

    # Seed with first detected face if present
    for pt in raw_points:
        if pt is not None:
            cur_x, cur_y = pt
            break

    for pt in raw_points:
        if pt is None:
            # Gently drift toward center if speaker disappears for long stretches
            cur_x += 0.02 * (0.5 - cur_x)
            cur_y += 0.02 * (0.45 - cur_y)
        else:
            tx, ty = pt
            dx = abs(tx - cur_x)
            dy = abs(ty - cur_y)
            if dx > snap_threshold or dy > snap_threshold:
                # Scene cut or jump-cut switched framing -> snap immediately
                cur_x, cur_y = tx, ty
            else:
                if dx > deadband:
                    cur_x = (1.0 - alpha) * cur_x + alpha * tx
                if dy > deadband:
                    cur_y = (1.0 - alpha) * cur_y + alpha * ty
        smoothed.append((cur_x, cur_y))

    return smoothed


def reframe_and_zoom_video(
    input_video: str,
    output_video: str,
    log_path: str,
    vertical_9_16: bool = True,
    face_tracking: bool = True,
    punch_zoom: bool = True,
    segment_durations: list[float] | None = None,
    progress_cb=None,
) -> tuple[int, int]:
    """
    Reframe video to 9:16 (or original aspect) with smooth face tracking
    and face-centered alternating punch-in zooms.
    Returns (out_width, out_height).
    """
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for face tracking: {input_video}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    if vertical_9_16:
        out_w, out_h = 1080, 1920
        src_ratio = src_w / src_h
        target_ratio = 9 / 16
        if src_ratio > target_ratio:
            base_h = float(src_h)
            base_w = base_h * target_ratio
        else:
            base_w = float(src_w)
            base_h = base_w / target_ratio
    else:
        out_w = src_w - (src_w % 2)
        out_h = src_h - (src_h % 2)
        base_w = float(out_w)
        base_h = float(out_h)

    # Pre-compute which frames belong to zoomed segments (odd segments)
    zoom_mask = [False] * (total_frames + 10)
    if punch_zoom and segment_durations:
        cur_frame = 0
        for idx, dur in enumerate(segment_durations):
            n_frames = max(1, int(round(dur * fps)))
            is_zoomed = (idx % 2 == 1)
            for f in range(cur_frame, min(len(zoom_mask), cur_frame + n_frames)):
                zoom_mask[f] = is_zoomed
            cur_frame += n_frames

    # Pass 1: Sample faces at ~6 fps
    sample_stride = max(1, int(round(fps / 6.0)))
    raw_samples: list[tuple[float, float] | None] = []

    if face_tracking:
        backend = _get_mediapipe_detector()
        frame_idx = 0
        last_det = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_stride == 0:
                last_det = _detect_primary_face_center(frame, backend)
            raw_samples.append(last_det)
            frame_idx += 1
        if backend[0] == "mediapipe":
            backend[2].close()
        tracks = _smooth_track(raw_samples)
    else:
        tracks = [(0.5, 0.5)] * total_frames

    # Pass 2: Render cropped/zoomed frames directly into FFmpeg pipe
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", input_video,
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-shortest",
        output_video,
    ]

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_file)
        assert proc.stdin is not None

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                cx_norm, cy_norm = tracks[frame_idx] if frame_idx < len(tracks) else (0.5, 0.45)
                is_zoom = zoom_mask[frame_idx] if frame_idx < len(zoom_mask) else False
                zoom = 1.14 if is_zoom else 1.0

                cw = max(2, int(round(base_w / zoom)))
                ch = max(2, int(round(base_h / zoom)))
                cw = min(src_w, cw - (cw % 2))
                ch = min(src_h, ch - (ch % 2))

                px = cx_norm * src_w
                py = cy_norm * src_h
                x1 = max(0, min(src_w - cw, int(round(px - cw / 2.0))))
                y1 = max(0, min(src_h - ch, int(round(py - ch / 2.0))))

                cropped = frame[y1 : y1 + ch, x1 : x1 + cw]
                resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
                proc.stdin.write(resized.tobytes())

                frame_idx += 1
                if progress_cb and frame_idx % 60 == 0:
                    pct = min(100, int(frame_idx * 100 / max(1, total_frames)))
                    progress_cb(pct)
        finally:
            cap.release()
            proc.stdin.close()
            ret = proc.wait()

    if ret != 0:
        err_txt = Path(log_path).read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg face-tracking encode failed:\n{err_txt[-1200:]}")

    return out_w, out_h