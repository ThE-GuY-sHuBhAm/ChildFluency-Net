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
    # Give the writer exact, playable boundaries. Never join across an unchecked clip.
    sections = []
    for clip in flagged:
        if sections and sections[-1][1] == clip["start"]:
            sections[-1][1] = clip["end"]
        else:
            sections.append([clip["start"], clip["end"]])
    focus = max(sections, key=lambda s: s[1]-s[0], default=[])
    times = [f"{t//60}:{t%60:02d}" for t in focus]
    adjacent = [c for c in clips if c["status"] == "below_threshold" and focus
                and (c["end"] == focus[0] or c["start"] == focus[1])]
    comparison = ("after" if any(c["start"] == focus[1] for c in adjacent)
                  else "before" if adjacent else None)
    return {"duration_seconds": duration, "threshold": threshold, "total_clips": len(clips),
            "analyzed_clips": sum(c["score"] is not None for c in clips),
            "flagged_clips": len(flagged),
            "sections_seconds": sections, "focus_times": times, "comparison": comparison,
            "clips": clips, "overlapping_windows": offsets}


def within_quota():
    now = time.monotonic()
    while _recent and _recent[0] <= now - 60:
        _recent.popleft()
    if len(_recent) >= 3:
        return False
    _recent.append(now)
    return True


PROMPT = """Write two short sentences to help someone listen back to this particular
recording. You have predictions only, not audio. The heading, counts, and exact
play buttons are already on screen. Use plain everyday English and speak directly
to the listener. Do not repeat the counts or explain the graph.
Read the ordered clips. sections_seconds groups adjacent marked clips.
When focus_times has two entries, describe where to listen using BOTH times
exactly, in order, separated by " to ". Use the actual pattern: is this an
isolated spot, the start of the recording, a longer stretch, or one of several?
Then ask an everyday listening question about the ease of moving from one
sound or word to the next. Use your own words. If comparison is "before" or
"after", ask how that feels compared with the speech immediately on THAT side.
If comparison is null, ask about the suggested part alone, with no comparison.
If focus_times is empty, invite the listener to replay any part where speaking
felt difficult. Do not give times. Never infer fluency from unchecked clips.
Use at most 30 words. No filler, no "please", no technical language.
Never claim to have heard anything, diagnose, label a speech event, rate
severity or suggest treatment. Never mention data, clusters, model scores,
windows, thresholds, predictions, or AI. Use no numbers other than the pair.
No heading or markdown. At most 200 characters. Return just the two sentences.
"""


def validate(text, data):
    text = " ".join(text.split()).replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"\b0([01]):(\d\d)\b", r"\1:\2", text)
    if not re.fullmatch(r"[A-Za-z0-9 ,.'()?:!-]{20,210}", text):
        return None
    if re.search(r"diagnos|sever(?:e|ity)|mild|moderate|disorder|patient|stutter|dysfluen|"
                 r"disfluen|block|repetit|prolong|therap|normal|abnormal|anxiet|"
                 r"treat|symptom|clinician|medical|syllable|impair|healthy|risk|"
                 r"\b(data|clusters?|scores?|model|windows?|thresholds?|predictions?|ai|"
                 r"highlights?|highlighted|flagged|metrics?|segments?)\b", text, re.I):
        return None
    # Reject shifted, incomplete or invented times even if they are in the recording.
    times = re.findall(r"\b[01]:\d\d\b", text)
    if times != data["focus_times"] or re.search(r"\d", re.sub(r"\b[01]:\d\d\b", "", text)):
        return None
    if any(side != data["comparison"] for side in re.findall(r"\b(before|after)\b", text.lower())):
        return None
    if not re.search(r"\b(listen|replay|hear|notice|compare|play)\b", text, re.I):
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
