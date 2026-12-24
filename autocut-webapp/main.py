import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from editor.pipeline import run_edit_pipeline

app = FastAPI(title="AutoCut Studio API")

BASE_DIR = Path(__file__).parent
JOBS_DIR = BASE_DIR / "workspace_jobs"
JOBS_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

executor = ThreadPoolExecutor(max_workers=2)
JOBS: dict[str, dict] = {}


def _run_job(
    job_id: str,
    input_path: str,
    output_path: str,
    settings: dict,
    bgm_path: str | None,
    custom_broll_paths: list[str],
):
    JOBS[job_id]["status"] = "processing"

    def update_cb(pct: int, msg: str):
        JOBS[job_id]["progress"] = pct
        JOBS[job_id]["message"] = msg
        logs = JOBS[job_id]["logs"]
        if not logs or logs[-1] != msg:
            logs.append(msg)

    try:
        summary = run_edit_pipeline(
            input_path=input_path,
            output_path=output_path,
            settings=settings,
            bgm_path=bgm_path,
            custom_broll_paths=custom_broll_paths,
            update_cb=update_cb,
        )
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["progress"] = 100
        JOBS[job_id]["summary"] = summary
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["message"] = str(exc)
        JOBS[job_id]["logs"].append(f"ERROR: {exc}")


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    settings: str = Form(...),
    bgm: UploadFile | None = File(None),
    custom_broll: list[UploadFile] = File(default=[]),
):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    parsed_settings = json.loads(settings)
    # Fall back to server environment keys if user leaves fields blank
    parsed_settings["pexels_api_key"] = parsed_settings.get("pexels_api_key") or os.getenv("PEXELS_API_KEY", "")
    parsed_settings["pixabay_api_key"] = parsed_settings.get("pixabay_api_key") or os.getenv("PIXABAY_API_KEY", "")
    parsed_settings["openai_api_key"] = parsed_settings.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")

    vid_ext = Path(video.filename or "input.mp4").suffix or ".mp4"
    input_path = job_dir / f"source{vid_ext}"
    with open(input_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    bgm_path = None
    if bgm and bgm.filename:
        bgm_ext = Path(bgm.filename).suffix or ".mp3"
        bgm_file = job_dir / f"bgm{bgm_ext}"
        with open(bgm_file, "wb") as f:
            shutil.copyfileobj(bgm.file, f)
        bgm_path = str(bgm_file)

    custom_broll_paths = []
    for idx, bfile in enumerate(custom_broll):
        if bfile and bfile.filename:
            b_ext = Path(bfile.filename).suffix or ".mp4"
            b_dst = job_dir / f"custom_broll_{idx}{b_ext}"
            with open(b_dst, "wb") as f:
                shutil.copyfileobj(bfile.file, f)
            custom_broll_paths.append(str(b_dst))

    output_path = job_dir / "final_edited.mp4"

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Queued for editing...",
        "logs": ["Uploaded media to studio workspace."],
        "summary": None,
    }

    executor.submit(
        _run_job,
        job_id,
        str(input_path),
        str(output_path),
        parsed_settings,
        bgm_path,
        custom_broll_paths,
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}/video")
def download_video(job_id: str):
    out_file = JOBS_DIR / job_id / "final_edited.mp4"
    if not out_file.exists():
        raise HTTPException(status_code=404, detail="Edited video not ready")
    return FileResponse(
        path=str(out_file),
        media_type="video/mp4",
        filename=f"autocut_{job_id}.mp4",
    )