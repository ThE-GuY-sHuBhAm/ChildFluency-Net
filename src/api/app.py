"""Vaani inference for the local app and the restricted public research demo."""
import asyncio
import hashlib
from collections import deque
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from src.api import report_wording

GUARDED = os.getenv("VAANI_GUARDED", "0") == "1"
INT8 = not GUARDED and os.getenv("VAANI_INT8", "0") == "1"
if GUARDED:
    from src.api.guarded import GuardedModel, HIGH, LOW, valid_signal
elif INT8:
    from src.api.int8 import Int8Model
else:
    import torch
    from src.models.childfluency import ChildFluencyNet

ROOT = Path(__file__).resolve().parents[2]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
TARGET_SR = PARAMS["data"]["target_sr"]
WINDOW_SEC = PARAMS["data"]["window_sec"]
STRIDE_SEC = PARAMS["data"]["stride_sec"]
MIN_RMS = PARAMS["data"]["min_rms"]
MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 300
PUBLIC = os.getenv("VAANI_PUBLIC_DEMO", "0") == "1"
if (GUARDED or INT8 or os.getenv("RENDER") == "true") and not PUBLIC:
    raise RuntimeError("Render and ONNX runtimes require VAANI_PUBLIC_DEMO=1.")
DEMO_SECONDS = int(os.getenv("VAANI_DEMO_SECONDS", "30"))
if not 4 <= DEMO_SECONDS <= 30:
    raise RuntimeError("VAANI_DEMO_SECONDS must be between 4 and 30.")
DEMO_BYTES = DEMO_SECONDS * TARGET_SR * 2
DEMO_SHA256 = "a462f178e3b07462c3e2e6264b9ec9fa4ed52f5498682fcd005e5f5c17e2b439"
recent = deque()
MODEL_FILE = "vaani-guarded-v11.zip" if GUARDED else "vaani-int8.zip" if INT8 else "stage2_fyp_best.pt"
CHECKPOINT = Path(os.getenv("DISFLUENCY_CHECKPOINT", ROOT / "models" / MODEL_FILE))
log = logging.getLogger("uvicorn.error")
busy = threading.Lock()


def checkpoint_path():
    """Local mounts take precedence. Only hosted demo mode may fetch weights."""
    if CHECKPOINT.is_file():
        return CHECKPOINT
    repo = os.getenv("VAANI_MODEL_REPO")
    if not PUBLIC or not repo:
        raise RuntimeError(f"FYP checkpoint missing at {CHECKPOINT}. Set DISFLUENCY_CHECKPOINT.")
    revision = os.getenv("VAANI_GUARDED_REVISION" if GUARDED else "VAANI_MODEL_REVISION", "")
    token = os.getenv("VAANI_MODEL_TOKEN")
    if not token or not re.fullmatch("[a-fA-F0-9]{40}", revision):
        raise RuntimeError("Set a private model read token and a 40-character model commit ID.")
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo_id=repo, filename=MODEL_FILE,
                                    revision=revision, token=token))
    except Exception:
        raise RuntimeError("Private model download failed. Check the repository, revision and read access.") from None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    checkpoint = checkpoint_path()
    if PUBLIC:
        expected = (os.getenv("VAANI_GUARDED_SHA256") if GUARDED else
                    os.getenv("VAANI_INT8_SHA256") if INT8 else DEMO_SHA256)
        if not expected:
            raise RuntimeError("Set the verified SHA-256 digest for this ONNX release.")
        with checkpoint.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected.lower():
                raise RuntimeError("Vaani demo checkpoint failed integrity verification.")
    elif not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg must be installed and on PATH.")
    if GUARDED or INT8:
        app.state.model = GuardedModel(checkpoint) if GUARDED else Int8Model(checkpoint)
        details = (dict(detector="M9 Guarded", precision="fp32", low=LOW, high=HIGH)
                   if GUARDED else dict(epoch=24, precision="int8"))
        app.state.info = dict(checkpoint=checkpoint.name, **details, device="cpu",
                              public_demo=True, window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC,
                              target_sr=TARGET_SR, max_seconds=DEMO_SECONDS, max_bytes=DEMO_BYTES,
                              max_recording_seconds=60, gemini_reports=report_wording.enabled())
        try:
            yield
        finally:
            app.state.model = None
        return
    device = os.getenv("DISFLUENCY_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cpu", "cuda"):
        raise RuntimeError("DISFLUENCY_DEVICE must be cpu or cuda")
    torch.set_num_threads(min(2 if PUBLIC else 4, torch.get_num_threads()))
    ckpt = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if ckpt.get("stage") != "2_fyp":
        raise RuntimeError("Expected a within-UCLASS Stage 2 FYP checkpoint.")
    # Reuse the mapped tensors without allocating a second set of weights.
    with torch.device("meta"):
        model = ChildFluencyNet(**PARAMS["model"], from_checkpoint=True)
    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    model.to(device).eval()
    app.state.info = dict(checkpoint=checkpoint.name, epoch=int(ckpt["epoch"]),
                          val_f1=round(float(ckpt["val_f1"]), 4), device=device,
                          window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC, target_sr=TARGET_SR,
                          public_demo=PUBLIC, max_seconds=DEMO_SECONDS if PUBLIC else MAX_SECONDS,
                          max_bytes=DEMO_BYTES if PUBLIC else MAX_BYTES)
    del ckpt
    app.state.model = model
    log.info("Loaded %s on %s", checkpoint.name, device)
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(title="Vaani", version="1.1.0", lifespan=lifespan, openapi_url=None if PUBLIC else "/openapi.json")


@app.middleware("http")
async def limit_body(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Upload requires a content length."}, status_code=411)
        if PUBLIC and (len(size) > 10 or int(size) > DEMO_BYTES):
            return JSONResponse({"detail": f"Demo clips must be {DEMO_SECONDS} seconds or shorter."}, status_code=413)
        if len(size) > 10 or int(size) > MAX_BYTES + 65536:
            return JSONResponse({"detail": "Choose an audio file up to 50 MiB."}, status_code=413)
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if origin and origin not in (f"https://{host}", f"http://{host}"):
            return JSONResponse({"detail": "Use the application origin."}, status_code=403)
    response = await call_next(request)
    if PUBLIC:
        response.headers.update({
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), geolocation=(), microphone=(self)",
            "Cache-Control": "no-store",
        })
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": getattr(app.state, "model", None) is not None,
            "device": getattr(app.state, "info", {}).get("device")}


@app.get("/ready")
def ready():
    if not health()["model_loaded"]:
        raise HTTPException(503, "The trained model is unavailable.")
    return health()


@app.get("/model/info")
def model_info():
    ready()
    return {**app.state.info, "app_version": app.version}


def wants_report(request: Request):
    return ((GUARDED or INT8) and report_wording.enabled() and
            request.headers.get("x-vaani-report") == report_wording.CONSENT and
            request.headers.get("x-vaani-consent") == "adult-sample")


class ReportRequest(BaseModel):
    model_config = {"extra": "forbid", "strict": True}
    reference: str
    duration_seconds: float


@app.post("/report")
async def recording_report(request: Request, body: ReportRequest):
    if not wants_report(request):
        raise HTTPException(403, "Gemini reports require separate consent for an eligible test sample.")
    data = report_wording.consume(body.reference, body.duration_seconds)
    if not data:
        raise HTTPException(422, "Missing, expired or incomplete analysis.")
    if not report_wording.within_quota():
        raise HTTPException(429, "Report limit reached. Use the Vaani summary.")
    try:
        async with asyncio.timeout(16):
            summary = await asyncio.to_thread(report_wording.generate, data)
    except Exception:
        summary = None
    return {"summary": summary}


class WindowScore(BaseModel):
    window_idx: int
    start_sec: float
    end_sec: float
    sld_prob: float
    prediction: str
    repetition_cue: bool = False


class PredictionResponse(BaseModel):
    filename: str
    duration_sec: float
    threshold: float
    n_windows_total: int
    n_windows_positive: int
    positive_rate: float
    mean_window_score: float
    window_scores: list[WindowScore]
    processing_time_sec: float
    note: str


def decode(file: UploadFile) -> np.ndarray:
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Choose an audio file up to 50 MiB.")
    payload = file.file.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise HTTPException(413, "Choose an audio file up to 50 MiB.")
    # MP4/M4A metadata may come after the samples. Let FFmpeg seek back
    # within this bounded upload while keeping filesystem URLs disabled.
    source = ["-i", "pipe:0"]
    if payload[4:8] == b"ftyp":
        source = ["-read_ahead_limit", "-1", "-i", "cache:pipe:0"]
    # Decode from stdin with a bounded output. No user-provided path is opened.
    try:
        proc = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "cache,pipe",
            "-threads", "1", *source, "-map", "0:a:0", "-vn",
            "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(TARGET_SR),
            "-f", "f32le", "pipe:1",
        ], input=payload, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        raise HTTPException(422, "Decoding timed out. Try a shorter WAV file.")
    audio = np.frombuffer(proc.stdout, dtype="<f4")
    if proc.returncode or not audio.size or not np.isfinite(audio).all():
        raise HTTPException(422, "Could not decode this file. Try exporting it as WAV.")
    if audio.size > MAX_SECONDS * TARGET_SR:
        raise HTTPException(413, "Recordings must be five minutes or shorter.")
    if audio.size < WINDOW_SEC * TARGET_SR:
        raise HTTPException(422, f"Please provide at least {WINDOW_SEC:g} seconds of audio.")
    return audio


def torch_scores(model, windows, device):
    with torch.inference_mode():
        waveform = torch.from_numpy(windows).to(device)
        lpe = torch.full((len(windows), 6), 0.5, device=device)
        return torch.sigmoid(model(waveform, lpe)["sld_logit"]).cpu().tolist()


def predict_windows(audio, model, device, threshold):
    width = int(WINDOW_SEC * TARGET_SR)
    stride = int(STRIDE_SEC * TARGET_SR)
    starts = [s for s in range(0, len(audio) - width + 1, stride)
              if np.sqrt(np.mean(audio[s:s + width] ** 2)) >= MIN_RMS]
    if GUARDED:
        starts = [s for s in starts if valid_signal(audio[s:s + width])]
    scores = []
    size = 3 if GUARDED else 14 if INT8 else 4
    for offset in range(0, len(starts), size):
        batch = starts[offset:offset + size]
        windows = np.stack([audio[s:s + width] for s in batch])
        if GUARDED:
            probs, labels, cues = model.predict(windows)
            for s, prob, label, cue in zip(batch, probs, labels, cues):
                scores.append(WindowScore(window_idx=len(scores), start_sec=s / TARGET_SR,
                                          end_sec=(s + width) / TARGET_SR, sld_prob=prob,
                                          prediction=label, repetition_cue=bool(cue)))
            continue
        probs = model.evaluate(windows)[0] if INT8 else torch_scores(model, windows, device)
        for s, prob in zip(batch, probs):
            scores.append(WindowScore(window_idx=len(scores), start_sec=s / TARGET_SR,
                                      end_sec=(s + width) / TARGET_SR, sld_prob=prob,
                                      prediction="SLD" if prob >= threshold else "below_threshold"))
    return scores


def analyze(audio, filename, threshold, return_windows, started):
    try:
        scores = predict_windows(audio, app.state.model, app.state.info["device"], threshold)
        if not scores:
            raise HTTPException(422, "Check audio. No usable four-second clips found.",
                                headers={"X-Vaani-Silence": "1"})
        count = sum(w.prediction == "SLD" for w in scores)
        elapsed = round(time.monotonic() - started, 2)
        log.info("Scored %d windows in %.2f seconds", len(scores), elapsed)
        return dict(filename=filename, duration_sec=len(audio) / TARGET_SR,
                    threshold=threshold, n_windows_total=len(scores), n_windows_positive=count,
                    positive_rate=count / len(scores),
                    mean_window_score=sum(w.sld_prob for w in scores) / len(scores),
                    window_scores=scores if return_windows else [], processing_time_sec=elapsed,
                    note=("M9 Guarded. Use prediction, including uncertain, instead of threshold alone. "
                          if GUARDED else "Overlapping 4-second windows with neutral linguistic features. ") +
                         "The flagged fraction is not a clinical severity measure.")
    except HTTPException:
        raise
    except Exception:
        log.exception("Audio analysis failed")
        raise HTTPException(500, "Analysis failed. Check the local server logs.")


def acquire():
    ready()
    if not busy.acquire(blocking=False):
        raise HTTPException(429, "Another recording is being analyzed. Try again shortly.",
                            headers={"Retry-After": "5"})


def predict(file: UploadFile = File(...), threshold: float = Query(0.5, ge=0, le=1),
            return_windows: bool = True):
    """Analyze complete, non-silent windows. No recording-level diagnosis is inferred."""
    acquire()
    try:
        started = time.monotonic()
        return analyze(decode(file), file.filename or "audio", threshold, return_windows, started)
    finally:
        busy.release()


async def demo_predict(request: Request, response: Response, threshold: float | None = Query(None, ge=0, le=1)):
    # The browser sends only mono 16 kHz signed PCM. No multipart parser,
    # filename, container metadata or server-side media decoder on this route.
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Use the Vaani demo to prepare your audio.")
    if request.headers.get("x-vaani-consent") != "adult-sample":
        raise HTTPException(403, "Confirm permission to process this sample.")
    if GUARDED and threshold is not None and threshold != HIGH:
        raise HTTPException(422, "M9 uses fixed decision bands. Refresh Vaani and omit the threshold.")
    threshold = HIGH if GUARDED else .5 if threshold is None else threshold
    started = time.monotonic()
    while recent and recent[0] <= started - 60:
        recent.popleft()
    if len(recent) >= 6:
        retry = max(1, int(recent[0] + 60 - started) + 1)
        raise HTTPException(429, "Demo limit reached. Try again in a minute.",
                            headers={"Retry-After": str(retry)})
    acquire()
    try:
        recent.append(started)
        payload = bytearray()
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > DEMO_BYTES:
                    raise HTTPException(413, f"Demo clips must be {DEMO_SECONDS} seconds or shorter.")
                payload.extend(chunk)
        if len(payload) % 2 or len(payload) < 2 * TARGET_SR * WINDOW_SEC:
            raise HTTPException(422, f"Use 4 to {DEMO_SECONDS} seconds of audio.")
        audio = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        def remember(windows, headers):
            if wants_report(request):
                ref = report_wording.extend(request.headers.get("x-vaani-reference"),
                                            threshold, len(audio) / TARGET_SR, windows)
                if ref:
                    headers["X-Vaani-Reference"] = ref

        try:
            result = await run_in_threadpool(analyze, audio, "sample", threshold, True, started)
        except HTTPException as exc:
            if exc.headers and exc.headers.get("X-Vaani-Silence") == "1":
                remember([], exc.headers)
            raise
        remember(result["window_scores"], response.headers)
        return result
    except TimeoutError:
        raise HTTPException(408, "Upload timed out. Try a shorter clip.")
    finally:
        busy.release()


app.post("/predict", response_model=PredictionResponse)(demo_predict if PUBLIC else predict)


dist = ROOT / "frontend/dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
