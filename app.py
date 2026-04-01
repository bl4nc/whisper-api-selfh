from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import os
import shutil
import subprocess
import tempfile
from time import perf_counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from faster_whisper import BatchedInferencePipeline, WhisperModel


def load_env_file(path: str = ".env") -> None:
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


load_env_file()

CPU_COUNT = os.cpu_count() or 1
HOST = os.getenv("APP_HOST", "0.0.0.0")
PORT = env_int("APP_PORT", 8000)
LOG_LEVEL = os.getenv("APP_LOG_LEVEL", "info").lower()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "pt")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
WHISPER_CPU_THREADS = env_int("WHISPER_CPU_THREADS", CPU_COUNT)
WHISPER_NUM_WORKERS = env_int("WHISPER_NUM_WORKERS", 2)
WHISPER_BEAM_SIZE = env_int("WHISPER_BEAM_SIZE", 5)
WHISPER_BATCH_SIZE = env_int("WHISPER_BATCH_SIZE", 4)
WHISPER_CHUNK_LENGTH = env_int("WHISPER_CHUNK_LENGTH", 30)
WHISPER_VAD_FILTER = env_bool("WHISPER_VAD_FILTER", True)
WHISPER_VAD_MIN_SILENCE_MS = env_int("WHISPER_VAD_MIN_SILENCE_MS", 500)
WHISPER_FLASH_ATTENTION = env_bool("WHISPER_FLASH_ATTENTION", False)
FFMPEG_BIN = env_str("FFMPEG_BIN", "ffmpeg")
ffmpeg_lookup = shutil.which(FFMPEG_BIN)
FFMPEG_PATH = ffmpeg_lookup or FFMPEG_BIN
APP_FFMPEG_TIMEOUT_SEC = env_int("AUDIO_PREPROCESS_TIMEOUT_SEC", 1800)
AUDIO_PREPROCESS_ENABLED = env_bool("AUDIO_PREPROCESS_ENABLED", False)
AUDIO_PREPROCESS_PROFILE = env_str("AUDIO_PREPROCESS_PROFILE", "voice_clean")
AUDIO_PREPROCESS_FAIL_OPEN = env_bool("AUDIO_PREPROCESS_FAIL_OPEN", True)
AUDIO_PREPROCESS_FILTER = env_str("AUDIO_PREPROCESS_FILTER", "")
ASYNC_MAX_WORKERS = env_int("ASYNC_MAX_WORKERS", 1)
TEMP_DIR = os.getenv("TEMP_DIR")

logger = logging.getLogger("whisper_api")

AUDIO_FILTER_PROFILES = {
    "voice_light": "highpass=f=80,lowpass=f=7000,speechnorm=e=6.25:r=0.0001:l=1",
    "voice_clean": "highpass=f=80,lowpass=f=7000,afftdn=nf=-25,speechnorm=e=6.25:r=0.0001:l=1",
    "voice_focus": "highpass=f=100,lowpass=f=6500,afftdn=nf=-20,speechnorm=e=8:r=0.0001:l=1",
}


def build_model() -> tuple[WhisperModel, BatchedInferencePipeline]:
    model_kwargs = {}
    if WHISPER_FLASH_ATTENTION:
        model_kwargs["flash_attention"] = True

    model = WhisperModel(
        WHISPER_MODEL,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        cpu_threads=WHISPER_CPU_THREADS,
        num_workers=WHISPER_NUM_WORKERS,
        **model_kwargs,
    )

    return model, BatchedInferencePipeline(model)


def save_upload_to_temp(file: UploadFile) -> str:
    suffix = Path(file.filename or "audio").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=TEMP_DIR) as tmp:
        file.file.seek(0)
        shutil.copyfileobj(file.file, tmp)
        return tmp.name


def resolve_audio_filter() -> str:
    if AUDIO_PREPROCESS_FILTER:
        return AUDIO_PREPROCESS_FILTER

    try:
        return AUDIO_FILTER_PROFILES[AUDIO_PREPROCESS_PROFILE]
    except KeyError as exc:
        available = ", ".join(sorted(AUDIO_FILTER_PROFILES))
        raise ValueError(
            f"Unknown AUDIO_PREPROCESS_PROFILE='{AUDIO_PREPROCESS_PROFILE}'. "
            f"Available profiles: {available}"
        ) from exc


def preprocess_audio(path: str) -> tuple[str, bool]:
    if not AUDIO_PREPROCESS_ENABLED:
        return path, False

    filter_chain = resolve_audio_filter()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir=TEMP_DIR) as tmp:
        processed_path = tmp.name

    cmd = [
        FFMPEG_PATH,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-af",
        filter_chain,
        processed_path,
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=APP_FFMPEG_TIMEOUT_SEC,
        )
        return processed_path, True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        if os.path.exists(processed_path):
            os.remove(processed_path)

        message = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            message = exc.stderr.strip()

        if AUDIO_PREPROCESS_FAIL_OPEN:
            logger.warning("Audio preprocessing failed, falling back to original audio: %s", message)
            return path, False

        raise RuntimeError(f"Audio preprocessing failed: {message}") from exc


def transcribe_path(pipeline: BatchedInferencePipeline, path: str) -> dict[str, str | bool | None]:
    active_path = path
    preprocessed = False
    try:
        active_path, preprocessed = preprocess_audio(path)
        segments, info = pipeline.transcribe(
            active_path,
            language=WHISPER_LANGUAGE,
            beam_size=WHISPER_BEAM_SIZE,
            batch_size=WHISPER_BATCH_SIZE,
            chunk_length=WHISPER_CHUNK_LENGTH,
            vad_filter=WHISPER_VAD_FILTER,
            vad_parameters={"min_silence_duration_ms": WHISPER_VAD_MIN_SILENCE_MS},
        )

        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        return {
            "text": text,
            "language": info.language,
            "preprocessed": preprocessed,
            "preprocess_profile": AUDIO_PREPROCESS_PROFILE if preprocessed else None,
        }
    finally:
        if active_path != path and os.path.exists(active_path):
            os.remove(active_path)


def validate_runtime_config() -> None:
    if AUDIO_PREPROCESS_ENABLED:
        resolve_audio_filter()
        if not shutil.which(FFMPEG_PATH) and not os.path.exists(FFMPEG_PATH):
            raise RuntimeError(
                f"Audio preprocessing is enabled but ffmpeg was not found: '{FFMPEG_PATH}'"
            )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_job_state(filename: str | None) -> dict[str, Any]:
    job_id = uuid4().hex
    return {
        "job_id": job_id,
        "status": "queued",
        "filename": filename,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "started_at": None,
        "completed_at": None,
        "processing_seconds": None,
        "error": None,
        "result": None,
    }


def persist_job(app: FastAPI, job: dict[str, Any]) -> dict[str, Any]:
    with app.state.jobs_lock:
        app.state.jobs[job["job_id"]] = job
    return job


def update_job(app: FastAPI, job_id: str, **changes: Any) -> dict[str, Any]:
    with app.state.jobs_lock:
        job = app.state.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        job.update(changes)
        job["updated_at"] = utc_now()
        return dict(job)


def get_job(app: FastAPI, job_id: str) -> dict[str, Any]:
    with app.state.jobs_lock:
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return dict(job)


def run_transcription_job(app: FastAPI, job_id: str, path: str) -> None:
    started_perf = perf_counter()
    update_job(app, job_id, status="processing", started_at=utc_now())
    try:
        result = transcribe_path(app.state.pipeline, path)
        update_job(
            app,
            job_id,
            status="completed",
            completed_at=utc_now(),
            processing_seconds=round(perf_counter() - started_perf, 3),
            result=result,
        )
    except Exception as exc:
        logger.exception("Async transcription job %s failed", job_id)
        update_job(
            app,
            job_id,
            status="failed",
            completed_at=utc_now(),
            processing_seconds=round(perf_counter() - started_perf, 3),
            error=str(exc),
        )
    finally:
        if os.path.exists(path):
            os.remove(path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Loading Whisper model=%s device=%s compute_type=%s cpu_threads=%s num_workers=%s batch_size=%s preprocess=%s profile=%s",
        WHISPER_MODEL,
        WHISPER_DEVICE,
        WHISPER_COMPUTE_TYPE,
        WHISPER_CPU_THREADS,
        WHISPER_NUM_WORKERS,
        WHISPER_BATCH_SIZE,
        AUDIO_PREPROCESS_ENABLED,
        AUDIO_PREPROCESS_PROFILE,
    )
    validate_runtime_config()
    model, pipeline = await run_in_threadpool(build_model)
    app.state.model = model
    app.state.pipeline = pipeline
    app.state.jobs: dict[str, dict[str, Any]] = {}
    app.state.jobs_lock = Lock()
    app.state.executor = ThreadPoolExecutor(
        max_workers=ASYNC_MAX_WORKERS,
        thread_name_prefix="whisper-job",
    )
    logger.info("Whisper API is ready")
    yield
    app.state.executor.shutdown(wait=False, cancel_futures=False)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": WHISPER_MODEL,
        "device": WHISPER_DEVICE,
        "compute_type": WHISPER_COMPUTE_TYPE,
        "audio_preprocess_enabled": AUDIO_PREPROCESS_ENABLED,
        "audio_preprocess_profile": AUDIO_PREPROCESS_PROFILE if AUDIO_PREPROCESS_ENABLED else None,
        "async_max_workers": ASYNC_MAX_WORKERS,
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    tmp_path = None
    try:
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        return await run_in_threadpool(transcribe_path, app.state.pipeline, tmp_path)
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe-async", status_code=202)
async def transcribe_async(file: UploadFile = File(...)):
    tmp_path = None
    try:
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        job = persist_job(app, create_job_state(file.filename))
        app.state.executor.submit(run_transcription_job, app, job["job_id"], tmp_path)
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "filename": job["filename"],
            "status_url": f"/jobs/{job['job_id']}",
            "result_url": f"/jobs/{job['job_id']}/result",
        }
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    finally:
        await file.close()


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    return get_job(app, job_id)


@app.get("/jobs/{job_id}/result")
async def job_result(job_id: str):
    job = get_job(app, job_id)
    if job["status"] == "failed":
        raise HTTPException(status_code=500, detail=job["error"] or "Job failed")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Job is {job['status']}")
    return {
        **(job["result"] or {}),
        "job_id": job["job_id"],
        "status": job["status"],
        "processing_seconds": job["processing_seconds"],
        "started_at": job["started_at"],
        "completed_at": job["completed_at"],
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level=LOG_LEVEL)
