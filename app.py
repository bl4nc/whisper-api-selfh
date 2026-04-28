from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from time import perf_counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any
import unicodedata
from urllib import error as urllib_error
from urllib import request as urllib_request
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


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


def env_optional_int(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return int(value)


load_env_file()

CPU_COUNT = os.cpu_count() or 1
HOST = os.getenv("APP_HOST", "0.0.0.0")
PORT = env_int("APP_PORT", 8000)
LOG_LEVEL = os.getenv("APP_LOG_LEVEL", "info").lower()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "pt")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
WHISPER_CPU_COMPUTE_TYPE = env_str("WHISPER_CPU_COMPUTE_TYPE", "int8")
WHISPER_ALLOW_CPU_FALLBACK = env_bool("WHISPER_ALLOW_CPU_FALLBACK", True)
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
FFPROBE_BIN = env_str("FFPROBE_BIN", "ffprobe")
ffprobe_lookup = shutil.which(FFPROBE_BIN)
FFPROBE_PATH = ffprobe_lookup or FFPROBE_BIN
APP_FFMPEG_TIMEOUT_SEC = env_int("AUDIO_PREPROCESS_TIMEOUT_SEC", 1800)
AUDIO_PREPROCESS_ENABLED = env_bool("AUDIO_PREPROCESS_ENABLED", False)
AUDIO_PREPROCESS_PROFILE = env_str("AUDIO_PREPROCESS_PROFILE", "voice_clean")
AUDIO_PREPROCESS_FAIL_OPEN = env_bool("AUDIO_PREPROCESS_FAIL_OPEN", True)
AUDIO_PREPROCESS_FILTER = env_str("AUDIO_PREPROCESS_FILTER", "")
ASYNC_MAX_WORKERS = env_int("ASYNC_MAX_WORKERS", 1)
TEMP_DIR = os.getenv("TEMP_DIR")
CALLCENTER_KEEP_CHANNEL_FILES = env_bool("CALLCENTER_KEEP_CHANNEL_FILES", True)
DEFAULT_CALLCENTER_OUTPUT_DIR = os.path.join(
    TEMP_DIR or tempfile.gettempdir(),
    "whisper-api-callcenter",
)
CALLCENTER_OUTPUT_DIR = env_str("CALLCENTER_OUTPUT_DIR", DEFAULT_CALLCENTER_OUTPUT_DIR)
CALLCENTER_TRANSCRIPTION_BACKEND = (
    env_str("CALLCENTER_TRANSCRIPTION_BACKEND") or "faster-whisper"
).lower()
CALLCENTER_LLM_ENABLED = env_bool("CALLCENTER_LLM_ENABLED", False)
CALLCENTER_LLM_URL = env_str("CALLCENTER_LLM_URL", "")
CALLCENTER_LLM_MODEL = env_str("CALLCENTER_LLM_MODEL", "")
CALLCENTER_LLM_API_KEY = env_str("CALLCENTER_LLM_API_KEY", "")
CALLCENTER_LLM_TIMEOUT_SEC = env_int("CALLCENTER_LLM_TIMEOUT_SEC", 60)
CALLCENTER_REVIEW_LLM_URL = env_str("CALLCENTER_REVIEW_LLM_URL") or CALLCENTER_LLM_URL
CALLCENTER_REVIEW_LLM_MODEL = env_str("CALLCENTER_REVIEW_LLM_MODEL") or CALLCENTER_LLM_MODEL
CALLCENTER_REVIEW_LLM_API_KEY = (
    env_str("CALLCENTER_REVIEW_LLM_API_KEY") or CALLCENTER_LLM_API_KEY
)
CALLCENTER_REVIEW_LLM_TIMEOUT_SEC = env_int(
    "CALLCENTER_REVIEW_LLM_TIMEOUT_SEC", CALLCENTER_LLM_TIMEOUT_SEC
)
CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS = env_str("CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS", "")
CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC = env_float(
    "CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC", 20.0
)
WHISPERX_MODEL = env_str("WHISPERX_MODEL") or WHISPER_MODEL
WHISPERX_ALIGN_ENABLED = env_bool("WHISPERX_ALIGN_ENABLED", True)
WHISPERX_DIARIZATION_ENABLED = env_bool("WHISPERX_DIARIZATION_ENABLED", False)
WHISPERX_HF_TOKEN = env_str("WHISPERX_HF_TOKEN") or env_str("HUGGINGFACE_TOKEN", "")
WHISPERX_MIN_SPEAKERS = env_optional_int("WHISPERX_MIN_SPEAKERS")
WHISPERX_MAX_SPEAKERS = env_optional_int("WHISPERX_MAX_SPEAKERS")

logger = logging.getLogger("whisper_api")

AUDIO_FILTER_PROFILES = {
    "voice_light": "highpass=f=80,lowpass=f=7000,speechnorm=e=6.25:r=0.0001:l=1",
    "voice_clean": "highpass=f=80,lowpass=f=7000,afftdn=nf=-25,speechnorm=e=6.25:r=0.0001:l=1",
    "voice_focus": "highpass=f=100,lowpass=f=6500,afftdn=nf=-20,speechnorm=e=8:r=0.0001:l=1",
}

CALLCENTER_SEGMENT_MERGE_GAP_SEC = 0.35
CALLCENTER_DUPLICATE_CHANNEL_SIMILARITY = 0.92
CALLCENTER_LLM_TEXT_LIMIT = 6000
CALLCENTER_TRANSCRIPTION_BACKENDS = {"faster-whisper", "whisperx"}
ROLE_ORDER = {"operator": 0, "customer": 1, "unknown": 2}
ROLE_OPPOSITES = {"operator": "customer", "customer": "operator"}
OPERATOR_HINTS = (
    ("ligacao esta sendo gravada", 6),
    ("ligacao esta sendo monitorada", 6),
    ("central de atendimento", 5),
    ("meu nome e", 3),
    ("aqui e", 3),
    ("falo da", 3),
    ("posso ajudar", 4),
    ("em que posso ajudar", 4),
    ("com quem eu falo", 3),
    ("falo com", 2),
    ("me confirma", 4),
    ("o senhor", 3),
    ("a senhora", 3),
    ("cpf", 3),
    ("protocolo", 3),
    ("numero do pedido", 3),
    ("setor", 2),
    ("abrir chamado", 2),
    ("encaminhar", 2),
    ("cadastro", 2),
    ("empresa", 2),
)
CUSTOMER_HINTS = (
    ("estou ligando", 4),
    ("eu gostaria", 4),
    ("eu queria", 4),
    ("quero", 3),
    ("preciso", 3),
    ("nao recebi", 3),
    ("nao consigo", 3),
    ("minha conta", 3),
    ("meu pedido", 3),
    ("meu problema", 3),
    ("fui cobrado", 3),
    ("cancelar", 3),
    ("reclamacao", 3),
    ("por que", 2),
    ("meu nome e", 2),
)
NAME_PATTERNS = (
    re.compile(
        r"\b(?:meu nome e|quem fala e|aqui e|eu sou|sou o|sou a)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ' -]{1,60})",
        re.IGNORECASE,
    ),
)
NAME_STOPWORDS = {
    "atendente",
    "cliente",
    "contato",
    "operador",
    "senhor",
    "senhora",
    "sr",
    "sra",
    "central",
    "empresa",
    "suporte",
    "ligando",
    "falando",
    "aqui",
    "meu",
    "nome",
    "sou",
    "o",
    "a",
    "de",
    "da",
    "do",
}
QUALITY_POSITIVE_HINTS = (
    ("obrigado", "agradecimento"),
    ("muito obrigado", "agradecimento"),
    ("perfeito", "sinal_positivo"),
    ("resolvido", "resolucao"),
    ("vou ajudar", "disposicao"),
    ("posso ajudar", "disposicao"),
    ("entendi", "escuta_ativa"),
    ("claro", "clareza"),
    ("certo", "clareza"),
)
QUALITY_NEGATIVE_HINTS = (
    ("nao consigo", "dificuldade"),
    ("nao recebi", "reclamacao"),
    ("nao funciona", "problema"),
    ("quero cancelar", "cancelamento"),
    ("cancelar", "cancelamento"),
    ("reclamacao", "reclamacao"),
    ("problema", "problema"),
    ("demorando", "demora"),
    ("demora", "demora"),
    ("insatisfeito", "insatisfacao"),
    ("erro", "erro"),
)


def build_pipeline(
    *,
    device: str,
    compute_type: str,
) -> tuple[WhisperModel, BatchedInferencePipeline]:
    model_kwargs = {}
    if WHISPER_FLASH_ATTENTION:
        model_kwargs["flash_attention"] = True

    model = WhisperModel(
        WHISPER_MODEL,
        device=device,
        compute_type=compute_type,
        cpu_threads=WHISPER_CPU_THREADS,
        num_workers=WHISPER_NUM_WORKERS,
        **model_kwargs,
    )

    return model, BatchedInferencePipeline(model)


def should_fallback_to_cpu(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        hint in message
        for hint in (
            "cuda failed",
            "cuda driver version is insufficient",
            "cuda error",
            "cudnn",
            "cuda runtime version",
        )
    )


def build_model() -> tuple[WhisperModel, BatchedInferencePipeline, str, str, bool]:
    requested_device = WHISPER_DEVICE
    requested_compute_type = WHISPER_COMPUTE_TYPE

    try:
        model, pipeline = build_pipeline(
            device=requested_device,
            compute_type=requested_compute_type,
        )
        return model, pipeline, requested_device, requested_compute_type, False
    except RuntimeError as exc:
        if not (
            WHISPER_ALLOW_CPU_FALLBACK
            and requested_device.lower() == "cuda"
            and should_fallback_to_cpu(exc)
        ):
            raise

        logger.warning(
            "Failed to initialize Whisper on CUDA (%s). Falling back to CPU with compute_type=%s.",
            exc,
            WHISPER_CPU_COMPUTE_TYPE,
        )
        model, pipeline = build_pipeline(
            device="cpu",
            compute_type=WHISPER_CPU_COMPUTE_TYPE,
        )
        return model, pipeline, "cpu", WHISPER_CPU_COMPUTE_TYPE, True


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


def round_seconds(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return None


def int_or_default(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    ascii_text = ascii_text.lower()
    ascii_text = re.sub(r"[^0-9a-z\s]", " ", ascii_text)
    return re.sub(r"\s+", " ", ascii_text).strip()


def truncate_text(value: str, limit: int = CALLCENTER_LLM_TEXT_LIMIT) -> str:
    compact = re.sub(r"\s+", " ", value or "").strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def role_scores(text: str) -> dict[str, int]:
    normalized = normalize_text(text)
    operator_score = 0
    customer_score = 0

    for phrase, weight in OPERATOR_HINTS:
        if phrase in normalized:
            operator_score += weight

    for phrase, weight in CUSTOMER_HINTS:
        if phrase in normalized:
            customer_score += weight

    if normalized.startswith(("bom dia", "boa tarde", "boa noite")):
        operator_score += 1

    if " senhor " in f" {normalized} " or " senhora " in f" {normalized} ":
        operator_score += 1

    if " eu " in f" {normalized} " or normalized.startswith("eu "):
        customer_score += 1

    if " minha " in f" {normalized} " or " meu " in f" {normalized} ":
        customer_score += 1

    return {"operator": operator_score, "customer": customer_score}


def guess_role(text: str) -> dict[str, Any]:
    scores = role_scores(text)
    operator_score = scores["operator"]
    customer_score = scores["customer"]
    delta = operator_score - customer_score

    if operator_score == 0 and customer_score == 0:
        return {
            "role": "unknown",
            "confidence": "low",
            "scores": scores,
            "reason": "no_clear_keywords",
        }

    if abs(delta) <= 1:
        return {
            "role": "unknown",
            "confidence": "low",
            "scores": scores,
            "reason": "scores_too_close",
        }

    confidence = "high" if abs(delta) >= 4 else "medium"
    return {
        "role": "operator" if delta > 0 else "customer",
        "confidence": confidence,
        "scores": scores,
        "reason": "keyword_scoring",
    }


def extract_explicit_name(text: str) -> str | None:
    for pattern in NAME_PATTERNS:
        match = pattern.search(text or "")
        if not match:
            continue

        candidate = re.sub(r"\s+", " ", match.group(1)).strip(" -")
        candidate = re.split(r"\b(?:da|do|de|e|para|com)\b", candidate, maxsplit=1)[0].strip()
        parts = [part for part in candidate.split() if normalize_text(part) not in NAME_STOPWORDS]
        if not parts:
            continue

        cleaned = " ".join(parts[:3]).strip()
        if len(cleaned) < 2:
            continue

        return cleaned.title()

    return None


def build_llm_endpoint(url: str) -> str:
    trimmed = (url or "").strip().rstrip("/")
    if not trimmed:
        return ""
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/v1/chat/completions"


def extract_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in LLM response")

    depth = 0
    in_string = False
    escape = False

    for index in range(start, len(text)):
        char = text[index]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise ValueError("Incomplete JSON object in LLM response")


def resolve_transcription_backend(value: str | None) -> str:
    normalized = (value or "").strip().lower()
    aliases = {
        "faster": "faster-whisper",
        "faster_whisper": "faster-whisper",
        "fasterwhisper": "faster-whisper",
        "whisperx": "whisperx",
        "whisper-x": "whisperx",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in CALLCENTER_TRANSCRIPTION_BACKENDS:
        available = ", ".join(sorted(CALLCENTER_TRANSCRIPTION_BACKENDS))
        raise ValueError(f"Unsupported transcription backend '{value}'. Available: {available}")
    return normalized


def resolve_transcription_backend_or_http(value: str | None) -> str:
    try:
        return resolve_transcription_backend(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def format_seconds_label(value: float | None) -> str:
    if value is None:
        return "unknown"

    total_milliseconds = int(round(value * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def llm_is_configured(url: str | None = None, model: str | None = None) -> bool:
    effective_url = CALLCENTER_LLM_URL if url is None else url
    effective_model = CALLCENTER_LLM_MODEL if model is None else model
    return bool(effective_url and effective_model)


def review_llm_is_configured(model: str | None = None) -> bool:
    effective_model = CALLCENTER_REVIEW_LLM_MODEL if model is None else model
    return llm_is_configured(CALLCENTER_REVIEW_LLM_URL, effective_model)


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_sec: int | None = None,
) -> dict[str, Any] | None:
    effective_url = CALLCENTER_LLM_URL if url is None else url
    effective_model = CALLCENTER_LLM_MODEL if model is None else model
    effective_api_key = CALLCENTER_LLM_API_KEY if api_key is None else api_key
    effective_timeout = CALLCENTER_LLM_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    endpoint = build_llm_endpoint(effective_url)
    if not endpoint or not llm_is_configured(effective_url, effective_model):
        return None

    payload = {
        "model": effective_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    headers = {"Content-Type": "application/json"}
    if effective_api_key:
        headers["Authorization"] = f"Bearer {effective_api_key}"

    request = urllib_request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib_request.urlopen(request, timeout=effective_timeout) as response:
            raw_response = response.read().decode("utf-8")
    except (urllib_error.URLError, TimeoutError, ValueError) as exc:
        logger.warning("Call center LLM request failed: %s", exc)
        return None

    try:
        body = json.loads(raw_response)
        content = body["choices"][0]["message"]["content"]
        json_payload = extract_json_object(content if isinstance(content, str) else json.dumps(content))
        return json.loads(json_payload)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Call center LLM response parsing failed: %s", exc)
        return None


def whisperx_is_available() -> bool:
    try:
        importlib.import_module("whisperx")
        return True
    except ImportError:
        return False


def get_whisperx_module():
    try:
        return importlib.import_module("whisperx")
    except ImportError as exc:
        raise RuntimeError(
            "WhisperX nao esta instalado. Instale as dependencias opcionais para usar backend=whisperx."
        ) from exc


def clear_torch_cache() -> None:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return

    if getattr(torch, "cuda", None) and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_whisperx_speaker_bounds() -> tuple[int | None, int | None]:
    return WHISPERX_MIN_SPEAKERS, WHISPERX_MAX_SPEAKERS


def get_whisperx_asr_model(app: FastAPI):
    whisperx = get_whisperx_module()
    with app.state.whisperx_lock:
        if (
            app.state.whisperx_asr_model is None
            or app.state.whisperx_asr_model_name != WHISPERX_MODEL
        ):
            logger.info(
                "Loading WhisperX model=%s device=%s compute_type=%s",
                WHISPERX_MODEL,
                WHISPER_DEVICE,
                WHISPER_COMPUTE_TYPE,
            )
            app.state.whisperx_asr_model = whisperx.load_model(
                WHISPERX_MODEL,
                WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
            app.state.whisperx_asr_model_name = WHISPERX_MODEL
    return app.state.whisperx_asr_model


def get_whisperx_align_model(app: FastAPI, language_code: str):
    whisperx = get_whisperx_module()
    language = (language_code or WHISPER_LANGUAGE or "pt").strip().lower()

    with app.state.whisperx_lock:
        cached = app.state.whisperx_align_models.get(language)
        if cached is None:
            logger.info("Loading WhisperX align model for language=%s", language)
            cached = whisperx.load_align_model(language_code=language, device=WHISPER_DEVICE)
            app.state.whisperx_align_models[language] = cached
    return cached


def get_whisperx_diarization_pipeline(app: FastAPI):
    if not WHISPERX_HF_TOKEN:
        raise RuntimeError(
            "WhisperX diarization requer WHISPERX_HF_TOKEN com acesso ao modelo speaker-diarization-community-1."
        )

    whisperx = get_whisperx_module()
    with app.state.whisperx_lock:
        if app.state.whisperx_diarization_pipeline is None:
            diarize_module = importlib.import_module("whisperx.diarize")
            logger.info("Loading WhisperX diarization pipeline")
            app.state.whisperx_diarization_pipeline = diarize_module.DiarizationPipeline(
                token=WHISPERX_HF_TOKEN,
                device=WHISPER_DEVICE,
            )
    return app.state.whisperx_diarization_pipeline


def extract_whisperx_words(segment: dict[str, Any]) -> list[dict[str, Any]]:
    words = []
    for word in segment.get("words", []) or []:
        text = re.sub(r"\s+", " ", str(word.get("word") or "")).strip()
        if not text:
            continue
        words.append(
            {
                "word": text,
                "start": round_seconds(word.get("start")),
                "end": round_seconds(word.get("end")),
                "score": round_seconds(word.get("score")),
                "speaker_label": word.get("speaker"),
            }
        )
    return words


def transcribe_path_segments_whisperx(
    app: FastAPI,
    path: str,
    *,
    use_diarization: bool,
) -> dict[str, Any]:
    active_path = path
    preprocessed = False
    diarization_used = False
    diarization_segments = None

    try:
        active_path, preprocessed = preprocess_audio(path)
        whisperx = get_whisperx_module()
        model = get_whisperx_asr_model(app)
        audio = whisperx.load_audio(active_path)
        result = model.transcribe(audio, batch_size=WHISPER_BATCH_SIZE)
        language = (result.get("language") or WHISPER_LANGUAGE or "pt").strip().lower()

        segments = result.get("segments", [])
        if WHISPERX_ALIGN_ENABLED and segments:
            try:
                align_model, metadata = get_whisperx_align_model(app, language)
                result = whisperx.align(
                    segments,
                    align_model,
                    metadata,
                    audio,
                    WHISPER_DEVICE,
                    return_char_alignments=False,
                )
                segments = result.get("segments", segments)
            except Exception as exc:
                logger.warning("WhisperX alignment failed, keeping raw segments: %s", exc)

        if use_diarization:
            diarization_pipeline = get_whisperx_diarization_pipeline(app)
            min_speakers, max_speakers = get_whisperx_speaker_bounds()
            diarize_kwargs: dict[str, Any] = {}
            if min_speakers is not None:
                diarize_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                diarize_kwargs["max_speakers"] = max_speakers

            diarization_segments = diarization_pipeline(audio, **diarize_kwargs)
            result = whisperx.assign_word_speakers(diarization_segments, result)
            segments = result.get("segments", segments)
            diarization_used = True

        collected_segments = []
        text_parts = []
        speech_seconds = 0.0
        last_end = None
        speaker_labels = set()

        for index, segment in enumerate(segments, start=1):
            text = re.sub(r"\s+", " ", str(segment.get("text") or "")).strip()
            if not text:
                continue

            start = round_seconds(segment.get("start"))
            end = round_seconds(segment.get("end"))
            duration_seconds = None
            if start is not None and end is not None:
                duration_seconds = round(max(end - start, 0.0), 3)
                speech_seconds += duration_seconds
                last_end = end

            speaker_label = segment.get("speaker")
            if speaker_label:
                speaker_labels.add(str(speaker_label))

            words = extract_whisperx_words(segment)
            for word in words:
                if word.get("speaker_label"):
                    speaker_labels.add(str(word["speaker_label"]))

            collected_segments.append(
                {
                    "id": index,
                    "start": start,
                    "end": end,
                    "duration_seconds": duration_seconds,
                    "text": text,
                    "speaker_label": speaker_label,
                    "words": words,
                }
            )
            text_parts.append(text)

        return {
            "text": " ".join(text_parts),
            "language": language,
            "language_probability": None,
            "segments": collected_segments,
            "speech_seconds": round(speech_seconds, 3),
            "duration_seconds": last_end,
            "segment_count": len(collected_segments),
            "preprocessed": preprocessed,
            "preprocess_profile": AUDIO_PREPROCESS_PROFILE if preprocessed else None,
            "backend": "whisperx",
            "alignment_used": WHISPERX_ALIGN_ENABLED,
            "diarization_used": diarization_used,
            "speaker_labels": sorted(speaker_labels),
            "speaker_count": len(speaker_labels),
            "diarization_segments": diarization_segments,
        }
    finally:
        if active_path != path and os.path.exists(active_path):
            os.remove(active_path)
        clear_torch_cache()


def enrich_multichannel_roles_with_llm(channels: list[dict[str, Any]]) -> dict[str, Any] | None:
    channel_payload = [
        {
            "channel_index": channel["channel_index"],
            "transcript_excerpt": truncate_text(channel["text"]),
            "name_hint": channel.get("speaker_name"),
        }
        for channel in channels
        if channel.get("text")
    ]
    if not channel_payload:
        return None

    system_prompt = (
        "Voce analisa chamadas de call center em portugues. "
        "Identifique qual canal parece ser do operador e qual parece ser do cliente. "
        "Extraia nomes apenas quando estiverem explicitos. "
        "Retorne somente JSON valido."
    )
    user_prompt = (
        "Analise os canais abaixo e responda no formato "
        '{"participants":[{"channel_index":1,"role":"operator|customer|unknown","name":null,"confidence":"high|medium|low","reason":"..."}]}.\n'
        f"Canais: {json.dumps(channel_payload, ensure_ascii=False)}"
    )
    return call_llm_json(system_prompt, user_prompt)


def enrich_call_names_with_llm(text: str) -> dict[str, Any] | None:
    compact_text = truncate_text(text, limit=9000)
    if not compact_text:
        return None

    system_prompt = (
        "Voce extrai dados estruturados de chamadas de call center em portugues. "
        "Se um nome nao estiver explicito, use null. "
        "Retorne somente JSON valido."
    )
    user_prompt = (
        "Analise a transcricao abaixo e responda no formato "
        '{"operator_name":null,"customer_name":null,"notes":["..."]}.\n'
        f"Transcricao: {compact_text}"
    )
    return call_llm_json(system_prompt, user_prompt)


def create_callcenter_output_dir(persist: bool) -> str:
    if persist:
        request_dir = os.path.join(CALLCENTER_OUTPUT_DIR, uuid4().hex)
        os.makedirs(request_dir, exist_ok=True)
        return request_dir
    return tempfile.mkdtemp(prefix="callcenter-", dir=TEMP_DIR)


def probe_audio_stream(path: str) -> dict[str, Any]:
    cmd = [
        FFPROBE_PATH,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        path,
    ]

    try:
        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=APP_FFMPEG_TIMEOUT_SEC,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        message = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            message = exc.stderr.strip()
        raise RuntimeError(f"Audio probe failed: {message}") from exc

    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError("ffprobe returned invalid JSON") from exc

    audio_streams = [
        stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"
    ]
    if not audio_streams:
        raise RuntimeError("No audio stream found in file")

    stream = audio_streams[0]
    duration = round_seconds(stream.get("duration") or payload.get("format", {}).get("duration"))
    return {
        "stream_index": int_or_default(stream.get("index"), 0),
        "codec": stream.get("codec_name"),
        "channels": int_or_default(stream.get("channels"), 1),
        "channel_layout": stream.get("channel_layout"),
        "sample_rate": int_or_default(stream.get("sample_rate"), 0),
        "duration_seconds": duration,
    }


def split_audio_channels(
    path: str, output_dir: str, channels: int, audio_stream_index: int = 0
) -> list[dict[str, Any]]:
    if channels < 2:
        return []

    results = []
    for channel_index in range(channels):
        output_path = os.path.join(output_dir, f"channel_{channel_index + 1}.wav")
        cmd = [
            FFMPEG_PATH,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            path,
            "-map_channel",
            f"0.{audio_stream_index}.{channel_index}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            output_path,
        ]

        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=APP_FFMPEG_TIMEOUT_SEC,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
            message = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                message = exc.stderr.strip()
            raise RuntimeError(f"Channel split failed: {message}") from exc

        results.append({"channel_index": channel_index + 1, "path": output_path})

    return results


def transcribe_path_segments(
    pipeline: BatchedInferencePipeline, path: str
) -> dict[str, str | bool | None | list[dict[str, Any]] | float]:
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

        collected_segments = []
        text_parts = []
        speech_seconds = 0.0
        last_end = None

        for index, segment in enumerate(segments, start=1):
            text = segment.text.strip()
            if not text:
                continue

            start = round_seconds(segment.start)
            end = round_seconds(segment.end)
            duration_seconds = None
            if start is not None and end is not None:
                duration_seconds = round(max(end - start, 0.0), 3)
                speech_seconds += duration_seconds
                last_end = end

            collected_segments.append(
                {
                    "id": index,
                    "start": start,
                    "end": end,
                    "duration_seconds": duration_seconds,
                    "text": text,
                }
            )
            text_parts.append(text)

        return {
            "text": " ".join(text_parts),
            "language": info.language,
            "language_probability": round_seconds(getattr(info, "language_probability", None)),
            "segments": collected_segments,
            "speech_seconds": round(speech_seconds, 3),
            "duration_seconds": last_end,
            "segment_count": len(collected_segments),
            "preprocessed": preprocessed,
            "preprocess_profile": AUDIO_PREPROCESS_PROFILE if preprocessed else None,
        }
    finally:
        if active_path != path and os.path.exists(active_path):
            os.remove(active_path)


def transcribe_path(pipeline: BatchedInferencePipeline, path: str) -> dict[str, str | bool | None]:
    result = transcribe_path_segments(pipeline, path)
    return {
        "text": result["text"],
        "language": result["language"],
        "preprocessed": result["preprocessed"],
        "preprocess_profile": result["preprocess_profile"],
    }


def transcribe_audio_path_segments(
    app: FastAPI,
    path: str,
    *,
    backend: str,
    use_diarization: bool,
) -> dict[str, Any]:
    resolved_backend = resolve_transcription_backend(backend)
    if resolved_backend == "whisperx":
        return transcribe_path_segments_whisperx(
            app,
            path,
            use_diarization=use_diarization,
        )
    return transcribe_path_segments(app.state.pipeline, path)


def text_similarity(left: str, right: str) -> float:
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def build_channel_role_assignments(
    channels: list[dict[str, Any]], use_llm: bool, notes: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    llm_result = None
    llm_participants = {}

    if use_llm and llm_is_configured():
        llm_result = enrich_multichannel_roles_with_llm(channels)
        if llm_result:
            for item in llm_result.get("participants", []):
                channel_index = item.get("channel_index")
                if channel_index is None:
                    continue
                llm_participants[int(channel_index)] = item
        else:
            notes.append("LLM habilitado, mas a classificacao por canal caiu para heuristica.")
    elif use_llm:
        notes.append("LLM solicitado, mas CALLCENTER_LLM_URL/CALLCENTER_LLM_MODEL nao estao configurados.")

    assignments = []
    for channel in channels:
        guess = guess_role(channel.get("text", ""))
        channel_assignment = {
            "participant_id": f"channel_{channel['channel_index']}",
            "channel_index": channel["channel_index"],
            "role": guess["role"],
            "role_confidence": guess["confidence"],
            "role_reason": guess["reason"],
            "role_scores": guess["scores"],
            "speaker_name": extract_explicit_name(channel.get("text", "")),
        }

        llm_participant = llm_participants.get(channel["channel_index"])
        if llm_participant:
            llm_role = llm_participant.get("role")
            if llm_role in {"operator", "customer", "unknown"}:
                channel_assignment["role"] = llm_role
                channel_assignment["role_confidence"] = llm_participant.get("confidence", "medium")
                channel_assignment["role_reason"] = llm_participant.get("reason", "llm_mapping")
            if llm_participant.get("name"):
                channel_assignment["speaker_name"] = llm_participant["name"]

        assignments.append(channel_assignment)

    active_assignments = [item for item in assignments if item["role_scores"]["operator"] or item["role_scores"]["customer"]]
    if len(active_assignments) == 2:
        roles = {item["role"] for item in active_assignments}
        if roles <= {"unknown"} or len(roles) == 1:
            strongest_operator = max(
                active_assignments,
                key=lambda item: (
                    item["role_scores"]["operator"] - item["role_scores"]["customer"],
                    item["role_scores"]["operator"],
                ),
            )
            strongest_customer = max(
                active_assignments,
                key=lambda item: (
                    item["role_scores"]["customer"] - item["role_scores"]["operator"],
                    item["role_scores"]["customer"],
                ),
            )

            if strongest_operator["channel_index"] != strongest_customer["channel_index"]:
                for assignment in assignments:
                    if assignment["channel_index"] == strongest_operator["channel_index"]:
                        assignment["role"] = "operator"
                        assignment["role_reason"] = "paired_channel_best_effort"
                    elif assignment["channel_index"] == strongest_customer["channel_index"]:
                        assignment["role"] = "customer"
                        assignment["role_reason"] = "paired_channel_best_effort"

    return assignments, llm_result


def merge_adjacent_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not segments:
        return []

    merged: list[dict[str, Any]] = []

    for segment in sorted(
        segments,
        key=lambda item: (
            item.get("start") is None,
            item.get("start") if item.get("start") is not None else float("inf"),
            item.get("channel_index") or 0,
        ),
    ):
        current = dict(segment)
        current["source_segment_ids"] = list(segment.get("source_segment_ids", [segment.get("id")]))

        if not merged:
            merged.append(current)
            continue

        previous = merged[-1]
        same_participant = previous.get("participant_id") == current.get("participant_id")
        same_channel = previous.get("channel_index") == current.get("channel_index")
        previous_end = previous.get("end")
        current_start = current.get("start")
        gap = None
        if previous_end is not None and current_start is not None:
            gap = current_start - previous_end

        if same_participant and same_channel and gap is not None and gap <= CALLCENTER_SEGMENT_MERGE_GAP_SEC:
            previous["text"] = f"{previous['text']} {current['text']}".strip()
            previous["end"] = current.get("end") or previous.get("end")
            previous["duration_seconds"] = round_seconds(
                (previous.get("end") or 0.0) - (previous.get("start") or 0.0)
            )
            previous["source_segment_ids"].extend(current["source_segment_ids"])
            continue

        merged.append(current)

    for index, segment in enumerate(merged, start=1):
        segment["id"] = index
        segment["source_segment_count"] = len(segment.get("source_segment_ids", []))

    return merged


def annotate_timeline(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    previous_segment = None
    last_end_by_role: dict[str, float] = {}

    for segment in segments:
        start = segment.get("start")
        end = segment.get("end")
        role = segment.get("speaker_role") or "unknown"

        if previous_segment and start is not None and previous_segment.get("end") is not None:
            segment["gap_from_previous_segment_seconds"] = round(
                max(start - previous_segment["end"], 0.0),
                3,
            )
        else:
            segment["gap_from_previous_segment_seconds"] = None

        other_end_candidates = [
            value for key, value in last_end_by_role.items() if key != role and value is not None
        ]
        if start is not None and other_end_candidates:
            segment["response_delay_from_previous_other_speaker_seconds"] = round(
                max(start - max(other_end_candidates), 0.0),
                3,
            )
        else:
            segment["response_delay_from_previous_other_speaker_seconds"] = None

        if end is not None:
            last_end_by_role[role] = end
        previous_segment = segment

    return segments


def build_channel_timeline(
    channels: list[dict[str, Any]], assignments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    assignment_map = {item["channel_index"]: item for item in assignments}
    timeline = []

    for channel in channels:
        assignment = assignment_map[channel["channel_index"]]
        for segment in channel.get("segments", []):
            timeline.append(
                {
                    "id": segment["id"],
                    "participant_id": assignment["participant_id"],
                    "speaker_role": assignment["role"],
                    "speaker_name": assignment.get("speaker_name"),
                    "channel_index": channel["channel_index"],
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "duration_seconds": segment.get("duration_seconds"),
                    "text": segment.get("text", ""),
                    "role_confidence": assignment.get("role_confidence"),
                    "role_reason": assignment.get("role_reason"),
                    "source_segment_ids": [segment["id"]],
                }
            )

    return annotate_timeline(merge_adjacent_segments(timeline))


def build_channel_participants(
    channels: list[dict[str, Any]], assignments: list[dict[str, Any]], timeline: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    turns_by_participant: dict[str, int] = {}
    for segment in timeline:
        turns_by_participant[segment["participant_id"]] = (
            turns_by_participant.get(segment["participant_id"], 0) + 1
        )

    channel_map = {channel["channel_index"]: channel for channel in channels}
    participants = []
    for assignment in assignments:
        channel = channel_map[assignment["channel_index"]]
        participants.append(
            {
                "participant_id": assignment["participant_id"],
                "role": assignment["role"],
                "name": assignment.get("speaker_name"),
                "channel_index": assignment["channel_index"],
                "channel_path": channel.get("path"),
                "speech_seconds": channel.get("speech_seconds"),
                "turn_count": turns_by_participant.get(assignment["participant_id"], 0),
                "segment_count": channel.get("segment_count"),
                "text": channel.get("text", ""),
                "role_confidence": assignment.get("role_confidence"),
                "role_reason": assignment.get("role_reason"),
            }
        )

    return sorted(
        participants,
        key=lambda item: (
            ROLE_ORDER.get(item["role"], 99),
            item.get("channel_index") or 0,
        ),
    )


def build_channel_response_payload(
    channels: list[dict[str, Any]], assignments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    assignment_map = {item["channel_index"]: item for item in assignments}
    payload = []

    for channel in channels:
        assignment = assignment_map[channel["channel_index"]]
        payload.append(
            {
                "channel_index": channel["channel_index"],
                "path": channel.get("path"),
                "participant_id": assignment["participant_id"],
                "role": assignment["role"],
                "name": assignment.get("speaker_name"),
                "speech_seconds": channel.get("speech_seconds"),
                "segment_count": channel.get("segment_count"),
                "preprocessed": channel.get("preprocessed"),
                "text": channel.get("text", ""),
            }
        )

    return payload


def group_segments_by_speaker_label(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}

    for segment in segments:
        speaker_label = str(segment.get("speaker_label") or "SPEAKER_UNKNOWN")
        entry = grouped.setdefault(
            speaker_label,
            {
                "speaker_label": speaker_label,
                "speech_seconds": 0.0,
                "segment_count": 0,
                "texts": [],
            },
        )
        entry["segment_count"] += 1
        if segment.get("duration_seconds") is not None:
            entry["speech_seconds"] += segment["duration_seconds"]
        if segment.get("text"):
            entry["texts"].append(segment["text"])

    payload = []
    for speaker in grouped.values():
        payload.append(
            {
                "speaker_label": speaker["speaker_label"],
                "speech_seconds": round(speaker["speech_seconds"], 3),
                "segment_count": speaker["segment_count"],
                "text": " ".join(speaker["texts"]).strip(),
            }
        )

    return sorted(payload, key=lambda item: item["speaker_label"])


def enrich_speaker_roles_with_llm(speakers: list[dict[str, Any]]) -> dict[str, Any] | None:
    speaker_payload = [
        {
            "speaker_label": speaker["speaker_label"],
            "transcript_excerpt": truncate_text(speaker["text"]),
        }
        for speaker in speakers
        if speaker.get("text")
    ]
    if not speaker_payload:
        return None

    system_prompt = (
        "Voce analisa chamadas de call center em portugues. "
        "Recebera falantes identificados por speaker_label a partir de diarizacao. "
        "Mapeie quem parece ser operador e quem parece ser cliente. "
        "Extraia nomes apenas quando estiverem explicitos. "
        "Retorne somente JSON valido."
    )
    user_prompt = (
        "Analise os falantes abaixo e responda no formato "
        '{"participants":[{"speaker_label":"SPEAKER_00","role":"operator|customer|unknown","name":null,"confidence":"high|medium|low","reason":"..."}]}.\n'
        f"Falantes: {json.dumps(speaker_payload, ensure_ascii=False)}"
    )
    return call_llm_json(system_prompt, user_prompt)


def build_speaker_role_assignments(
    speakers: list[dict[str, Any]], use_llm: bool, notes: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    llm_result = None
    llm_participants: dict[str, dict[str, Any]] = {}

    if use_llm and llm_is_configured():
        llm_result = enrich_speaker_roles_with_llm(speakers)
        if llm_result:
            for item in llm_result.get("participants", []):
                speaker_label = str(item.get("speaker_label") or "").strip()
                if speaker_label:
                    llm_participants[speaker_label] = item
        else:
            notes.append("LLM habilitado, mas o mapeamento dos speaker labels caiu para heuristica.")
    elif use_llm:
        notes.append("LLM solicitado, mas CALLCENTER_LLM_URL/CALLCENTER_LLM_MODEL nao estao configurados.")

    assignments = []
    for speaker in speakers:
        guess = guess_role(speaker.get("text", ""))
        assignment = {
            "participant_id": speaker["speaker_label"],
            "speaker_label": speaker["speaker_label"],
            "role": guess["role"],
            "role_confidence": guess["confidence"],
            "role_reason": guess["reason"],
            "role_scores": guess["scores"],
            "speaker_name": extract_explicit_name(speaker.get("text", "")),
        }

        llm_participant = llm_participants.get(speaker["speaker_label"])
        if llm_participant:
            llm_role = llm_participant.get("role")
            if llm_role in {"operator", "customer", "unknown"}:
                assignment["role"] = llm_role
                assignment["role_confidence"] = llm_participant.get("confidence", "medium")
                assignment["role_reason"] = llm_participant.get("reason", "llm_mapping")
            if llm_participant.get("name"):
                assignment["speaker_name"] = llm_participant["name"]

        assignments.append(assignment)

    active_assignments = [
        item for item in assignments if item["role_scores"]["operator"] or item["role_scores"]["customer"]
    ]
    if len(active_assignments) == 2:
        roles = {item["role"] for item in active_assignments}
        if roles <= {"unknown"} or len(roles) == 1:
            strongest_operator = max(
                active_assignments,
                key=lambda item: (
                    item["role_scores"]["operator"] - item["role_scores"]["customer"],
                    item["role_scores"]["operator"],
                ),
            )
            strongest_customer = max(
                active_assignments,
                key=lambda item: (
                    item["role_scores"]["customer"] - item["role_scores"]["operator"],
                    item["role_scores"]["customer"],
                ),
            )

            if strongest_operator["speaker_label"] != strongest_customer["speaker_label"]:
                for assignment in assignments:
                    if assignment["speaker_label"] == strongest_operator["speaker_label"]:
                        assignment["role"] = "operator"
                        assignment["role_reason"] = "paired_speaker_best_effort"
                    elif assignment["speaker_label"] == strongest_customer["speaker_label"]:
                        assignment["role"] = "customer"
                        assignment["role_reason"] = "paired_speaker_best_effort"

    return assignments, llm_result


def build_diarized_timeline(
    segments: list[dict[str, Any]], assignments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    assignment_map = {item["speaker_label"]: item for item in assignments}
    timeline = []

    for segment in segments:
        speaker_label = str(segment.get("speaker_label") or "SPEAKER_UNKNOWN")
        assignment = assignment_map.get(
            speaker_label,
            {
                "participant_id": speaker_label,
                "speaker_label": speaker_label,
                "role": "unknown",
                "speaker_name": None,
                "role_confidence": "low",
                "role_reason": "missing_assignment",
            },
        )
        timeline.append(
            {
                "id": segment["id"],
                "participant_id": assignment["participant_id"],
                "speaker_role": assignment["role"],
                "speaker_name": assignment.get("speaker_name"),
                "speaker_label": speaker_label,
                "channel_index": None,
                "start": segment.get("start"),
                "end": segment.get("end"),
                "duration_seconds": segment.get("duration_seconds"),
                "text": segment.get("text", ""),
                "role_confidence": assignment.get("role_confidence"),
                "role_reason": assignment.get("role_reason"),
                "source_segment_ids": [segment["id"]],
                "words": segment.get("words", []),
            }
        )

    return annotate_timeline(merge_adjacent_segments(timeline))


def build_diarized_participants(
    speakers: list[dict[str, Any]], assignments: list[dict[str, Any]], timeline: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    turns_by_participant: dict[str, int] = {}
    for segment in timeline:
        turns_by_participant[segment["participant_id"]] = (
            turns_by_participant.get(segment["participant_id"], 0) + 1
        )

    speaker_map = {speaker["speaker_label"]: speaker for speaker in speakers}
    participants = []
    for assignment in assignments:
        speaker = speaker_map[assignment["speaker_label"]]
        participants.append(
            {
                "participant_id": assignment["participant_id"],
                "role": assignment["role"],
                "name": assignment.get("speaker_name"),
                "speaker_label": assignment["speaker_label"],
                "channel_index": None,
                "channel_path": None,
                "speech_seconds": speaker.get("speech_seconds"),
                "turn_count": turns_by_participant.get(assignment["participant_id"], 0),
                "segment_count": speaker.get("segment_count"),
                "text": speaker.get("text", ""),
                "role_confidence": assignment.get("role_confidence"),
                "role_reason": assignment.get("role_reason"),
            }
        )

    return sorted(
        participants,
        key=lambda item: (
            ROLE_ORDER.get(item["role"], 99),
            item.get("speaker_label") or "",
        ),
    )


def classify_mixed_segments(
    segments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    annotated = []
    previous_role = None

    for segment in segments:
        guess = guess_role(segment.get("text", ""))
        role = guess["role"]

        if role == "unknown" and previous_role and len(segment.get("text", "").split()) <= 4:
            role = ROLE_OPPOSITES.get(previous_role, "unknown")
            guess["reason"] = "short_turn_best_effort"
            guess["confidence"] = "low"

        annotated_segment = {
            "id": segment["id"],
            "participant_id": role,
            "speaker_role": role,
            "speaker_name": None,
            "channel_index": None,
            "start": segment.get("start"),
            "end": segment.get("end"),
            "duration_seconds": segment.get("duration_seconds"),
            "text": segment.get("text", ""),
            "role_confidence": guess.get("confidence"),
            "role_reason": guess.get("reason"),
            "source_segment_ids": [segment["id"]],
        }
        annotated.append(annotated_segment)

        if role in {"operator", "customer"}:
            previous_role = role

    return annotate_timeline(merge_adjacent_segments(annotated))


def build_mixed_participants(
    segments: list[dict[str, Any]], names: dict[str, str | None]
) -> list[dict[str, Any]]:
    participants: dict[str, dict[str, Any]] = {}

    for segment in segments:
        participant_id = segment["participant_id"]
        entry = participants.setdefault(
            participant_id,
            {
                "participant_id": participant_id,
                "role": segment["speaker_role"],
                "name": names.get(segment["speaker_role"]),
                "channel_index": None,
                "channel_path": None,
                "speech_seconds": 0.0,
                "turn_count": 0,
                "segment_count": 0,
                "texts": [],
                "role_confidence": "low",
                "role_reason": "segment_heuristics",
            },
        )
        entry["turn_count"] += 1
        entry["segment_count"] += segment.get("source_segment_count", 1)
        if segment.get("duration_seconds") is not None:
            entry["speech_seconds"] += segment["duration_seconds"]
        if segment.get("text"):
            entry["texts"].append(segment["text"])

    payload = []
    for participant in participants.values():
        payload.append(
            {
                **participant,
                "speech_seconds": round(participant["speech_seconds"], 3),
                "text": " ".join(participant["texts"]).strip(),
            }
        )
        payload[-1].pop("texts", None)

    return sorted(payload, key=lambda item: ROLE_ORDER.get(item["role"], 99))


def analyze_callcenter_path(
    app: FastAPI,
    path: str,
    *,
    keep_channel_files: bool,
    use_llm: bool,
    transcription_backend: str,
    use_diarization: bool,
) -> dict[str, Any]:
    backend = resolve_transcription_backend(transcription_backend)
    notes: list[str] = []
    inspection: dict[str, Any]
    try:
        inspection = probe_audio_stream(path)
    except Exception as exc:
        logger.warning("Call center audio probe failed: %s", exc)
        inspection = {
            "stream_index": 0,
            "codec": None,
            "channels": 1,
            "channel_layout": None,
            "sample_rate": 0,
            "duration_seconds": None,
        }
        notes.append(f"Falha ao inspecionar canais do audio: {exc}")

    channel_dir = None
    raw_channels: list[dict[str, Any]] = []
    split_error = None
    duplicate_channels_detected = False

    if inspection.get("channels", 1) > 1:
        channel_dir = create_callcenter_output_dir(keep_channel_files)
        try:
            split_outputs = split_audio_channels(
                path,
                channel_dir,
                inspection["channels"],
                inspection.get("stream_index", 0),
            )
            for channel in split_outputs:
                transcription = transcribe_audio_path_segments(
                    app,
                    channel["path"],
                    backend=backend,
                    use_diarization=False,
                )
                raw_channels.append(
                    {
                        **channel,
                        **transcription,
                    }
                )

            meaningful_channels = [channel for channel in raw_channels if channel.get("text")]
            if len(meaningful_channels) == 2:
                similarity = text_similarity(
                    meaningful_channels[0]["text"], meaningful_channels[1]["text"]
                )
                if similarity >= CALLCENTER_DUPLICATE_CHANNEL_SIMILARITY:
                    duplicate_channels_detected = True
                    notes.append(
                        "Os canais separados parecem conter o mesmo audio; a rota usou a trilha mista para evitar duplicidade."
                    )
        except Exception as exc:
            split_error = str(exc)
            notes.append(f"Falha ao separar canais com ffmpeg: {exc}")
            logger.warning("Call center channel split failed: %s", exc)

    use_multichannel = bool(raw_channels) and not duplicate_channels_detected
    channel_split_payload = {
        "attempted": inspection.get("channels", 1) > 1,
        "used": use_multichannel,
        "source_channels": inspection.get("channels", 1),
        "output_dir": channel_dir if keep_channel_files else None,
        "kept_files": keep_channel_files,
        "duplicate_channels_detected": duplicate_channels_detected,
        "error": split_error,
        "channels": [],
    }

    if use_multichannel:
        assignments, llm_result = build_channel_role_assignments(raw_channels, use_llm, notes)
        timeline = build_channel_timeline(raw_channels, assignments)
        participants = build_channel_participants(raw_channels, assignments, timeline)
        channel_split_payload["channels"] = build_channel_response_payload(raw_channels, assignments)
        full_text = " ".join(segment["text"] for segment in timeline if segment.get("text")).strip()
        language = next((channel.get("language") for channel in raw_channels if channel.get("language")), None)
        preprocessed = any(bool(channel.get("preprocessed")) for channel in raw_channels)
        preprocess_profile = next(
            (
                channel.get("preprocess_profile")
                for channel in raw_channels
                if channel.get("preprocess_profile")
            ),
            None,
        )
    else:
        mixed_transcription = transcribe_audio_path_segments(
            app,
            path,
            backend=backend,
            use_diarization=use_diarization and backend == "whisperx",
        )
        llm_result = None

        if mixed_transcription.get("diarization_used") and mixed_transcription.get("speaker_labels"):
            speaker_groups = group_segments_by_speaker_label(mixed_transcription.get("segments", []))
            assignments, llm_result = build_speaker_role_assignments(
                speaker_groups,
                use_llm,
                notes,
            )
            timeline = build_diarized_timeline(mixed_transcription.get("segments", []), assignments)
            participants = build_diarized_participants(speaker_groups, assignments, timeline)
            if mixed_transcription.get("speaker_count", 0) > 2:
                notes.append(
                    "WhisperX identificou mais de dois falantes. Em call center isso pode indicar transferencia, supervisao ou diarizacao imperfeita."
                )
        else:
            timeline = classify_mixed_segments(mixed_transcription.get("segments", []))
            names = {
                "operator": extract_explicit_name(mixed_transcription.get("text", "")),
                "customer": None,
                "unknown": None,
            }
            if use_llm and llm_is_configured():
                llm_result = enrich_call_names_with_llm(mixed_transcription.get("text", ""))
                if llm_result:
                    if llm_result.get("operator_name"):
                        names["operator"] = llm_result["operator_name"]
                    if llm_result.get("customer_name"):
                        names["customer"] = llm_result["customer_name"]
                else:
                    notes.append("LLM habilitado, mas a extracao de nomes caiu para heuristica.")
            elif use_llm:
                notes.append("LLM solicitado, mas CALLCENTER_LLM_URL/CALLCENTER_LLM_MODEL nao estao configurados.")

            participants = build_mixed_participants(timeline, names)

        full_text = mixed_transcription.get("text", "")
        language = mixed_transcription.get("language")
        preprocessed = bool(mixed_transcription.get("preprocessed"))
        preprocess_profile = mixed_transcription.get("preprocess_profile")
        if raw_channels:
            fallback_assignments = []
            for channel in raw_channels:
                fallback_guess = guess_role(channel.get("text", ""))
                fallback_assignments.append(
                    {
                        "participant_id": f"channel_{channel['channel_index']}",
                        "channel_index": channel["channel_index"],
                        "role": fallback_guess["role"],
                        "role_confidence": fallback_guess["confidence"],
                        "role_reason": fallback_guess["reason"],
                        "role_scores": fallback_guess["scores"],
                        "speaker_name": extract_explicit_name(channel.get("text", "")),
                    }
                )
            channel_split_payload["channels"] = build_channel_response_payload(
                raw_channels,
                fallback_assignments,
            )
        else:
            channel_split_payload["channels"] = []

        if inspection.get("channels", 1) <= 1:
            if backend == "whisperx" and use_diarization:
                if mixed_transcription.get("diarization_used"):
                    notes.append(
                        "O audio de origem parece ser mono/misto. A separacao de falantes foi tentada com diarizacao do WhisperX."
                    )
                else:
                    notes.append(
                        "O audio de origem parece ser mono/misto. O WhisperX foi usado sem diarizacao efetiva, entao a atribuicao operador x cliente voltou para heuristica."
                    )
            else:
                notes.append(
                    "O audio de origem parece ser mono/misto. A atribuicao operador x cliente foi feita por heuristica e pode exigir diarizacao dedicada para maior precisao."
                )

    if channel_dir and not keep_channel_files:
        shutil.rmtree(channel_dir, ignore_errors=True)

    return {
        "text": full_text,
        "language": language,
        "preprocessed": preprocessed,
        "preprocess_profile": preprocess_profile,
        "callcenter": {
            "mode": "multichannel" if use_multichannel else "single_track",
            "transcription_backend": backend,
            "diarization_requested": bool(use_diarization and backend == "whisperx"),
            "diarization_used": bool(
                not use_multichannel and mixed_transcription.get("diarization_used")
            )
            if "mixed_transcription" in locals()
            else False,
            "source_audio": inspection,
            "channel_split": channel_split_payload,
            "participants": participants,
            "segments": timeline,
            "llm_enrichment": llm_result,
            "notes": notes,
        },
    }


def extract_phrase_matches(
    segments: list[dict[str, Any]], hints: tuple[tuple[str, str], ...], limit: int = 10
) -> list[dict[str, Any]]:
    matches = []
    for segment in segments:
        normalized = normalize_text(segment.get("text", ""))
        if not normalized:
            continue

        for phrase, category in hints:
            if phrase in normalized:
                matches.append(
                    {
                        "speaker_role": segment.get("speaker_role"),
                        "speaker_name": segment.get("speaker_name"),
                        "start": segment.get("start"),
                        "end": segment.get("end"),
                        "text": segment.get("text"),
                        "category": category,
                        "matched_phrase": phrase,
                    }
                )
                break

        if len(matches) >= limit:
            break

    return matches


def build_callcenter_quality_metrics(
    callcenter_result: dict[str, Any], operator_delay_threshold_seconds: float
) -> dict[str, Any]:
    callcenter = callcenter_result.get("callcenter", {})
    participants = callcenter.get("participants", [])
    segments = callcenter.get("segments", [])

    speech_totals = {"operator": 0.0, "customer": 0.0, "unknown": 0.0}
    turn_totals = {"operator": 0, "customer": 0, "unknown": 0}
    for participant in participants:
        role = participant.get("role") or "unknown"
        if role not in speech_totals:
            role = "unknown"
        speech_totals[role] += float(participant.get("speech_seconds") or 0.0)
        turn_totals[role] += int(participant.get("turn_count") or 0)

    operator_delays = []
    for segment in segments:
        if segment.get("speaker_role") != "operator":
            continue
        response_delay = segment.get("response_delay_from_previous_other_speaker_seconds")
        if response_delay is None:
            continue
        if float(response_delay) >= operator_delay_threshold_seconds:
            operator_delays.append(
                {
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "response_delay_seconds": response_delay,
                    "speaker_name": segment.get("speaker_name"),
                    "text": segment.get("text"),
                }
            )

    participants_by_role = {
        role: [participant for participant in participants if participant.get("role") == role]
        for role in ("operator", "customer", "unknown")
    }
    longest_operator_delay = max(
        (
            float(segment.get("response_delay_from_previous_other_speaker_seconds") or 0.0)
            for segment in segments
            if segment.get("speaker_role") == "operator"
            and segment.get("response_delay_from_previous_other_speaker_seconds") is not None
        ),
        default=0.0,
    )

    return {
        "call_duration_seconds": callcenter.get("source_audio", {}).get("duration_seconds"),
        "operator_speech_seconds": round(speech_totals["operator"], 3),
        "customer_speech_seconds": round(speech_totals["customer"], 3),
        "unknown_speech_seconds": round(speech_totals["unknown"], 3),
        "operator_turn_count": turn_totals["operator"],
        "customer_turn_count": turn_totals["customer"],
        "unknown_turn_count": turn_totals["unknown"],
        "participant_count": len(participants),
        "operator_count": len(participants_by_role["operator"]),
        "customer_count": len(participants_by_role["customer"]),
        "unknown_count": len(participants_by_role["unknown"]),
        "operator_delay_threshold_seconds": operator_delay_threshold_seconds,
        "slow_operator_responses": operator_delays,
        "slow_operator_response_count": len(operator_delays),
        "longest_operator_response_delay_seconds": round(longest_operator_delay, 3),
        "positive_phrase_candidates": extract_phrase_matches(
            segments,
            QUALITY_POSITIVE_HINTS,
        ),
        "negative_phrase_candidates": extract_phrase_matches(
            segments,
            QUALITY_NEGATIVE_HINTS,
        ),
    }


def format_callcenter_transcript_for_review(segments: list[dict[str, Any]], limit: int = 160) -> str:
    lines = []
    for segment in segments[:limit]:
        speaker_role = segment.get("speaker_role") or "unknown"
        speaker_name = segment.get("speaker_name")
        speaker_label = segment.get("speaker_label")
        if speaker_name:
            speaker = f"{speaker_role}:{speaker_name}"
        elif speaker_label:
            speaker = f"{speaker_role}:{speaker_label}"
        else:
            speaker = speaker_role

        lines.append(
            f"[{format_seconds_label(segment.get('start'))} -> {format_seconds_label(segment.get('end'))}] {speaker}: {segment.get('text', '')}"
        )
    return "\n".join(lines)


def enrich_callcenter_review_with_llm(
    callcenter_result: dict[str, Any],
    metrics: dict[str, Any],
    *,
    review_model: str,
) -> dict[str, Any] | None:
    if not review_llm_is_configured(review_model):
        return None

    callcenter = callcenter_result.get("callcenter", {})
    payload = {
        "participants": [
            {
                "role": participant.get("role"),
                "name": participant.get("name"),
                "speech_seconds": participant.get("speech_seconds"),
                "turn_count": participant.get("turn_count"),
            }
            for participant in callcenter.get("participants", [])
        ],
        "metrics": metrics,
        "notes": callcenter.get("notes", []),
        "transcript": format_callcenter_transcript_for_review(callcenter.get("segments", [])),
    }

    system_prompt = (
        "Voce eh um analista senior de monitoria de qualidade para call center em portugues. "
        "Analise a ligacao, sem inventar informacoes ausentes, e retorne somente JSON valido. "
        "Se nao houver evidencia suficiente para um campo, use null, string vazia, lista vazia ou status unknown conforme apropriado. "
        "Sua analise deve ser estritamente baseada em evidencias do transcript e nas metricas fornecidas. "
        "Nao assuma cordialidade, resolucao, compliance ou empatia sem trecho explicito. "
        "Quando indicar ponto positivo, ponto de atencao, frase positiva, frase negativa, evento importante, risco ou oportunidade de melhoria, cite evidencias objetivas com speaker_role, start, end e texto quando possivel. "
        "Avalie pelo menos: abertura da chamada, identificacao do operador, entendimento do problema, clareza, empatia, ownership, tempo de resposta, tentativa de resolucao, encerramento e risco/compliance."
    )
    if CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS:
        system_prompt = f"{system_prompt} {CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS.strip()}"

    user_prompt = (
        "Analise a ligacao abaixo e responda exatamente no formato JSON "
        '{"call_summary":"","customer_intent":"","call_outcome":"resolved|partially_resolved|unresolved|unknown","sentiment":"positive|mixed|negative|neutral","risk_level":"low|medium|high","quality_score_overall":0,"score_breakdown":{"opening":0,"identification":0,"empathy":0,"clarity":0,"ownership":0,"responsiveness":0,"resolution":0,"closing":0,"compliance":0},"checklist":[{"item":"","status":"yes|partial|no|unknown","evidence":[]}],"positive_points":[],"attention_points":[],"operator_strengths":[],"operator_improvement_opportunities":[],"compliance_observations":[],"critical_alerts":[],"important_events":[],"response_time_findings":[],"positive_phrases":[{"speaker_role":"","start":0.0,"end":0.0,"text":"","reason":""}],"negative_phrases":[{"speaker_role":"","start":0.0,"end":0.0,"text":"","reason":""}],"next_steps":[]}.'
        "\nUse apenas evidencias presentes na ligacao e nas metricas.\n"
        f"Dados: {json.dumps(payload, ensure_ascii=False)}"
    )
    return call_llm_json(
        system_prompt,
        user_prompt,
        url=CALLCENTER_REVIEW_LLM_URL,
        model=review_model,
        api_key=CALLCENTER_REVIEW_LLM_API_KEY,
        timeout_sec=CALLCENTER_REVIEW_LLM_TIMEOUT_SEC,
    )


def analyze_callcenter_review_path(
    app: FastAPI,
    path: str,
    *,
    keep_channel_files: bool,
    use_llm: bool,
    transcription_backend: str,
    use_diarization: bool,
    review_model: str,
    operator_delay_threshold_seconds: float,
) -> dict[str, Any]:
    review_model = (review_model or "").strip() or CALLCENTER_REVIEW_LLM_MODEL
    callcenter_result = analyze_callcenter_path(
        app,
        path,
        keep_channel_files=keep_channel_files,
        use_llm=use_llm,
        transcription_backend=transcription_backend,
        use_diarization=use_diarization,
    )
    metrics = build_callcenter_quality_metrics(
        callcenter_result,
        operator_delay_threshold_seconds=operator_delay_threshold_seconds,
    )

    review_notes = []
    llm_review = enrich_callcenter_review_with_llm(
        callcenter_result,
        metrics,
        review_model=review_model,
    )
    if llm_review is None:
        review_notes.append(
            "LLM de review nao configurado ou indisponivel; retornando apenas sinais deterministicos de monitoria."
        )

    return {
        **callcenter_result,
        "quality_review": {
            "review_model": review_model or None,
            "metrics": metrics,
            "llm_review": llm_review,
            "notes": review_notes,
        },
    }


def validate_runtime_config() -> None:
    default_backend = resolve_transcription_backend(CALLCENTER_TRANSCRIPTION_BACKEND)
    if AUDIO_PREPROCESS_ENABLED:
        resolve_audio_filter()
        if not shutil.which(FFMPEG_PATH) and not os.path.exists(FFMPEG_PATH):
            raise RuntimeError(
                f"Audio preprocessing is enabled but ffmpeg was not found: '{FFMPEG_PATH}'"
            )

    if not shutil.which(FFPROBE_PATH) and not os.path.exists(FFPROBE_PATH):
        logger.warning("ffprobe nao encontrado em '%s'; rotas de call center podem falhar.", FFPROBE_PATH)

    if default_backend == "whisperx" and not whisperx_is_available():
        raise RuntimeError(
            "CALLCENTER_TRANSCRIPTION_BACKEND=whisperx, mas o pacote WhisperX nao esta instalado."
        )

    if WHISPERX_DIARIZATION_ENABLED and not WHISPERX_HF_TOKEN:
        logger.warning(
            "WhisperX diarization esta habilitado, mas WHISPERX_HF_TOKEN nao foi configurado."
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_job_state(
    filename: str | None,
    *,
    job_type: str = "transcribe",
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    job_id = uuid4().hex
    return {
        "job_id": job_id,
        "job_type": job_type,
        "status": "queued",
        "filename": filename,
        "options": options or {},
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


def run_callcenter_job(
    app: FastAPI,
    job_id: str,
    path: str,
    *,
    keep_channel_files: bool,
    use_llm: bool,
    transcription_backend: str,
    use_diarization: bool,
) -> None:
    started_perf = perf_counter()
    update_job(app, job_id, status="processing", started_at=utc_now())
    try:
        result = analyze_callcenter_path(
            app,
            path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
        )
        update_job(
            app,
            job_id,
            status="completed",
            completed_at=utc_now(),
            processing_seconds=round(perf_counter() - started_perf, 3),
            result=result,
        )
    except Exception as exc:
        logger.exception("Async call center job %s failed", job_id)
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


def run_callcenter_review_job(
    app: FastAPI,
    job_id: str,
    path: str,
    *,
    keep_channel_files: bool,
    use_llm: bool,
    transcription_backend: str,
    use_diarization: bool,
    review_model: str,
    operator_delay_threshold_seconds: float,
) -> None:
    started_perf = perf_counter()
    update_job(app, job_id, status="processing", started_at=utc_now())
    try:
        result = analyze_callcenter_review_path(
            app,
            path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
            review_model=review_model,
            operator_delay_threshold_seconds=operator_delay_threshold_seconds,
        )
        update_job(
            app,
            job_id,
            status="completed",
            completed_at=utc_now(),
            processing_seconds=round(perf_counter() - started_perf, 3),
            result=result,
        )
    except Exception as exc:
        logger.exception("Async call center review job %s failed", job_id)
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
        "Loading Whisper model=%s requested_device=%s requested_compute_type=%s cpu_threads=%s num_workers=%s batch_size=%s preprocess=%s profile=%s",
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
    model, pipeline, runtime_device, runtime_compute_type, cpu_fallback_used = await run_in_threadpool(
        build_model
    )
    app.state.model = model
    app.state.pipeline = pipeline
    app.state.runtime_device = runtime_device
    app.state.runtime_compute_type = runtime_compute_type
    app.state.cpu_fallback_used = cpu_fallback_used
    app.state.jobs: dict[str, dict[str, Any]] = {}
    app.state.jobs_lock = Lock()
    app.state.whisperx_lock = Lock()
    app.state.whisperx_asr_model = None
    app.state.whisperx_asr_model_name = None
    app.state.whisperx_align_models: dict[str, Any] = {}
    app.state.whisperx_diarization_pipeline = None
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
        "runtime_device": app.state.runtime_device,
        "runtime_compute_type": app.state.runtime_compute_type,
        "cpu_fallback_used": app.state.cpu_fallback_used,
        "audio_preprocess_enabled": AUDIO_PREPROCESS_ENABLED,
        "audio_preprocess_profile": AUDIO_PREPROCESS_PROFILE if AUDIO_PREPROCESS_ENABLED else None,
        "async_max_workers": ASYNC_MAX_WORKERS,
        "callcenter_transcription_backend": CALLCENTER_TRANSCRIPTION_BACKEND,
        "callcenter_keep_channel_files": CALLCENTER_KEEP_CHANNEL_FILES,
        "callcenter_llm_enabled": CALLCENTER_LLM_ENABLED,
        "callcenter_llm_configured": llm_is_configured(),
        "callcenter_review_llm_configured": review_llm_is_configured(),
        "whisperx_available": whisperx_is_available(),
        "whisperx_model": WHISPERX_MODEL,
        "whisperx_align_enabled": WHISPERX_ALIGN_ENABLED,
        "whisperx_diarization_enabled": WHISPERX_DIARIZATION_ENABLED,
        "whisperx_hf_token_configured": bool(WHISPERX_HF_TOKEN),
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


@app.post("/transcribe-callcenter")
async def transcribe_callcenter(
    file: UploadFile = File(...),
    keep_channel_files: bool = Form(CALLCENTER_KEEP_CHANNEL_FILES),
    use_llm: bool = Form(CALLCENTER_LLM_ENABLED),
    transcription_backend: str = Form(CALLCENTER_TRANSCRIPTION_BACKEND),
    use_diarization: bool = Form(WHISPERX_DIARIZATION_ENABLED),
):
    tmp_path = None
    try:
        transcription_backend = resolve_transcription_backend_or_http(transcription_backend)
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        return await run_in_threadpool(
            analyze_callcenter_path,
            app,
            tmp_path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
        )
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe-async", status_code=202)
async def transcribe_async(file: UploadFile = File(...)):
    tmp_path = None
    try:
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        job = persist_job(app, create_job_state(file.filename, job_type="transcribe"))
        app.state.executor.submit(run_transcription_job, app, job["job_id"], tmp_path)
        return {
            "job_id": job["job_id"],
            "job_type": job["job_type"],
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


@app.post("/transcribe-callcenter-async", status_code=202)
async def transcribe_callcenter_async(
    file: UploadFile = File(...),
    keep_channel_files: bool = Form(CALLCENTER_KEEP_CHANNEL_FILES),
    use_llm: bool = Form(CALLCENTER_LLM_ENABLED),
    transcription_backend: str = Form(CALLCENTER_TRANSCRIPTION_BACKEND),
    use_diarization: bool = Form(WHISPERX_DIARIZATION_ENABLED),
):
    tmp_path = None
    try:
        transcription_backend = resolve_transcription_backend_or_http(transcription_backend)
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        job = persist_job(
            app,
            create_job_state(
                file.filename,
                job_type="callcenter",
                options={
                    "keep_channel_files": keep_channel_files,
                    "use_llm": use_llm,
                    "transcription_backend": transcription_backend,
                    "use_diarization": use_diarization,
                },
            ),
        )
        app.state.executor.submit(
            run_callcenter_job,
            app,
            job["job_id"],
            tmp_path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
        )
        return {
            "job_id": job["job_id"],
            "job_type": job["job_type"],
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


@app.post("/transcribe-callcenter-review")
async def transcribe_callcenter_review(
    file: UploadFile = File(...),
    keep_channel_files: bool = Form(CALLCENTER_KEEP_CHANNEL_FILES),
    use_llm: bool = Form(CALLCENTER_LLM_ENABLED),
    transcription_backend: str = Form(CALLCENTER_TRANSCRIPTION_BACKEND),
    use_diarization: bool = Form(WHISPERX_DIARIZATION_ENABLED),
    review_model: str = Form(CALLCENTER_REVIEW_LLM_MODEL),
    operator_delay_threshold_seconds: float = Form(CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC),
):
    tmp_path = None
    try:
        transcription_backend = resolve_transcription_backend_or_http(transcription_backend)
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        return await run_in_threadpool(
            analyze_callcenter_review_path,
            app,
            tmp_path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
            review_model=review_model,
            operator_delay_threshold_seconds=operator_delay_threshold_seconds,
        )
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe-callcenter-review-async", status_code=202)
async def transcribe_callcenter_review_async(
    file: UploadFile = File(...),
    keep_channel_files: bool = Form(CALLCENTER_KEEP_CHANNEL_FILES),
    use_llm: bool = Form(CALLCENTER_LLM_ENABLED),
    transcription_backend: str = Form(CALLCENTER_TRANSCRIPTION_BACKEND),
    use_diarization: bool = Form(WHISPERX_DIARIZATION_ENABLED),
    review_model: str = Form(CALLCENTER_REVIEW_LLM_MODEL),
    operator_delay_threshold_seconds: float = Form(CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC),
):
    tmp_path = None
    try:
        transcription_backend = resolve_transcription_backend_or_http(transcription_backend)
        tmp_path = await run_in_threadpool(save_upload_to_temp, file)
        job = persist_job(
            app,
            create_job_state(
                file.filename,
                job_type="callcenter_review",
                options={
                    "keep_channel_files": keep_channel_files,
                    "use_llm": use_llm,
                    "transcription_backend": transcription_backend,
                    "use_diarization": use_diarization,
                    "review_model": review_model,
                    "operator_delay_threshold_seconds": operator_delay_threshold_seconds,
                },
            ),
        )
        app.state.executor.submit(
            run_callcenter_review_job,
            app,
            job["job_id"],
            tmp_path,
            keep_channel_files=keep_channel_files,
            use_llm=use_llm,
            transcription_backend=transcription_backend,
            use_diarization=use_diarization,
            review_model=review_model,
            operator_delay_threshold_seconds=operator_delay_threshold_seconds,
        )
        return {
            "job_id": job["job_id"],
            "job_type": job["job_type"],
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
        "job_type": job.get("job_type"),
        "status": job["status"],
        "processing_seconds": job["processing_seconds"],
        "started_at": job["started_at"],
        "completed_at": job["completed_at"],
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level=LOG_LEVEL)
