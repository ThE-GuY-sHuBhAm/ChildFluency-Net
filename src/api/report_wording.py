"""One opt-in Gemini report per completed adult research recording."""

import asyncio
from collections import deque
from http.client import HTTPSConnection
import json
import logging
import math
import os
import re
import secrets
import time

log = logging.getLogger("uvicorn.error")
MODEL = "gemini-3.1-flash-lite"
HOST = "generativelanguage.googleapis.com"
CONSENT = "adult-nonsensitive-research"
# Accessed only by the ASGI event loop in the single-worker demo.
_pending = {}
_recent = deque()


def enabled():
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def extend(previous, threshold, seconds, windows):
    """Rotate a one-use reference. Retain only numeric predictions, never audio."""
    if previous:
        record = _pending.pop(previous, None)
        if not record or record[0] != threshold:
            return None
        scores = record[1]
    else:
        scores = []
    count = 1 + (int(seconds) - 4) // 2
    if count < 1 or len(scores) + count > 29 or len(_pending) >= 100:
        return None
    by_start = {w.start_sec: w.sld_prob for w in windows}
    scores.extend(by_start.get(i * 2) for i in range(count))
    ref = secrets.token_urlsafe(24)
    _pending[ref] = (threshold, scores)
    asyncio.get_running_loop().call_later(900, _pending.pop, ref, None)
    return ref


def consume(ref, duration):
    record = _pending.pop(ref, None)
    if record is None:
        return None
    threshold, scores = record
    if not 4 <= duration <= 60 or len(scores) != 1 + math.floor((duration - 4) / 2):
        return None
    clips, offsets = [], []
    for i, score in enumerate(scores):
        start = i * 2
        item = {"start": start, "end": start + 4, "score": score,
                "status": "quiet" if score is None else
                          "highlighted" if score >= threshold else "below_threshold"}
        (offsets if i % 2 else clips).append(item)
    if duration % 4:
        clips.append({"start": int(duration // 4) * 4, "end": duration,
                      "score": None, "status": "too_short"})
    if not any(s is not None for s in scores):
        return None
    flagged = [c for c in clips if c["status"] == "highlighted"]
    replay = flagged or [c for c in clips if c["score"] is not None]
    return {"duration_seconds": duration, "threshold": threshold, "total_clips": len(clips),
            "analyzed_clips": sum(c["score"] is not None for c in clips),
            "flagged_clips": len(flagged),
            "allowed_replay_times": [f"0:{c['start']:02d}" for c in replay],
            "clips": clips, "overlapping_windows": offsets}


def within_quota():
    now = time.monotonic()
    while _recent and _recent[0] <= now - 60:
        _recent.popleft()
    if len(_recent) >= 3:
        return False
    _recent.append(now)
    return True


PROMPT = """Write a new plain-English report for this specific non-clinical audio
research recording. Read the complete ordered predictions in the JSON below.
Describe where highlights cluster or how scores change. Only 'clips' count:
overlapping_windows are extra checks across boundaries, never additional clips.
Quiet or short clips are unscored. Do not infer what was heard or why. No medical
claims, severity, diagnosis, speech types, advice or invented events. Write two
short sentences, at most 205 characters total, plain ASCII, no heading.
Use only 'clips' for timing. Include a replay suggestion with ONE timestamp
copied exactly from allowed_replay_times. All start and end fields are seconds.
If flagged_clips is zero, start with "No clips were highlighted". If the list of
allowed_replay_times is empty, omit timestamps. Do not include counts, any other
numbers or percentages. Return only the report text with no markdown.
"""


def validate(text, data):
    text = " ".join(text.split()).replace("’", "'").replace("–", "-").replace("—", "-")
    if not re.fullmatch(r"[A-Za-z0-9 ,.'():;-]{20,210}", text):
        return None
    if re.search(r"diagnos|sever(?:e|ity)|mild|moderate|disorder|patient|stutter|dysfluen|"
                 r"disfluen|block|repetit|prolong|therap|normal|abnormal|anxiet|"
                 r"treat|symptom|clinician|medical|syllable|pause|impair|healthy|risk", text, re.I):
        return None
    times = re.findall(r"\b0:\d\d\b", text)
    allowed = set(data["allowed_replay_times"])
    if re.search(r"\d", re.sub(r"\b0:\d\d\b", "", text)) or not set(times) <= allowed:
        return None
    if allowed and not times:
        return None
    negative = re.search(r"\bno (?:clips? (?:were |was |are )?)?(?:highlights?|flags?|flagged)|"
                         r"\bnone (?:of the clips )?were highlighted", text, re.I)
    if bool(negative) == bool(data["flagged_clips"]):
        return None
    return text


def generate(data):
    """One outbound request. No raw client input, credentials in URLs or retries."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    payload = {
        "contents": [{"parts": [{"text": PROMPT}, {"text": json.dumps(data, allow_nan=False)}]}],
        "generationConfig": {"maxOutputTokens": 250, "thinkingConfig": {"thinkingLevel": "minimal"}},
    }
    conn = HTTPSConnection(HOST, timeout=12)
    try:
        conn.request("POST", f"/v1beta/models/{MODEL}:generateContent",
                     body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        response = conn.getresponse()
        if response.status != 200:
            log.warning("Gemini report unavailable (HTTP %s). Using Vaani.", response.status)
            return None
        candidate = json.loads(response.read(32768))["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            return None
        return validate(candidate["content"]["parts"][0]["text"], data)
    except Exception:
        log.warning("Gemini report unavailable. Using Vaani.")
        return None
    finally:
        conn.close()
