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
    # Guarded decisions cannot be reconstructed from a single score cutoff.
    by_start = {w.start_sec: (w.sld_prob, getattr(w, "prediction", None)) for w in windows}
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
    for i, entry in enumerate(scores):
        score, decision = entry if entry is not None else (None, None)
        start = i * 2
        item = {"start": start, "end": start + 4, "score": score,
                "status": "quiet" if score is None else
                          "uncertain" if decision == "uncertain" else
                          "highlighted" if decision == "SLD" or
                          (decision is None and score >= threshold) else "below_threshold"}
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
    analyzed = sum(c["score"] is not None for c in clips)
    uncertain = [c for c in clips if c["status"] == "uncertain"]
    if not analyzed or (uncertain and not flagged):
        # An overlapping research window cannot stand in for a Personal clip.
        return None
    ranges = [f"{a//60}:{a%60:02d} to {b//60}:{b%60:02d}" for a, b in sections]
    return {"duration_seconds": duration, "threshold": threshold, "total_clips": len(clips),
            "analyzed_clips": analyzed, "flagged_clips": len(flagged),
            "uncertain_clips": len(uncertain),
            "clip_frequency": f"{len(flagged)} of {analyzed}",
            "sections_seconds": sections, "marked_ranges": ranges,
            "clips": clips, "overlapping_windows": offsets}


def within_quota():
    now = time.monotonic()
    while _recent and _recent[0] <= now - 60:
        _recent.popleft()
    if len(_recent) >= 3:
        return False
    _recent.append(now)
    return True


PROMPT = """Describe the results of this whole recording in plain English for a family.
You have clip predictions only. Write exactly two factual sentences.
Use statements only. No questions, suggestions, instructions or calls to listen.
Explain how often possible signs of stuttering appeared using the exact digits
in clip_frequency followed by 'four-second clips' (singular if only one checked).
Put this fraction and 'possible signs of stuttering' in a short opening sentence
(no more than 90 characters). End it with a period.
This fraction counts marked clips, never individual stutters or time spent stuttering.
Then describe where those clips fall in the recording in chronological order.
Use the supplied statuses, never infer a highlight from the numeric scores.
Discuss ONLY highlighted clips. Omit all discussion of uncertainty, even if
the count is zero. The application handles that separately. Do not describe
unmarked audio as clear, smooth or free of stuttering.
Mention EVERY range in marked_ranges exactly once, verbatim, including both ends.
Describe separated parts as separate. The ranges show the clips checked, not
precise event boundaries. If none were marked, report that without asserting
that the speaker is fluent. Ignore overlapping_windows for the Personal report.
Unchecked clips tell you nothing about speech. Do not speculate about a speaker,
assume age, identify types of stuttering, claim to have heard audio, diagnose,
rate severity or give advice. Avoid jargon and labels like data, clusters, scores,
thresholds and windows. No percentages, other numbers, heading, or markdown.
Stop after the second sentence. Never add a third sentence or a conclusion.
Keep it under 340 characters. Return only the paragraph.
"""


def validate(text, data):
    text = " ".join(text.split()).replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"\b0([01]):(\d\d)\b", r"\1:\2", text)
    text = re.sub(r"(\d:\d\d)\s*-\s*(\d:\d\d)", r"\1 to \2", text)
    if not re.fullmatch(r"[A-Za-z0-9 ,.'():-]{19,349}\.", text):
        return None
    if re.search(r"diagnos|sever(?:e|ity)|mild|moderate|disorder|patient|stuttered|stutters|"
                 r"dysfluen|disfluen|block|repetit|prolong|therap|normal|anxiet|treat|"
                 r"symptom|clinician|medical|syllable|impair|healthy|risk|"
                 r"\b(you|your|listen|hear|replay|review|notice|compare|try|please|"
                 r"child|children|fluently|fluent|episodes?|events?|times|percent|"
                 r"data|clusters?|scores?|model|windows?|thresholds?|predictions?|ai)\b|"
                 r"(?:^|\. )(?:do|did|does|can|could|is|are|was|were|how|what|where|when|why)\b", text, re.I):
        return None
    # Match every full section and the exact denominator, not just one plausible time.
    pattern = r"\b[01]:\d\d to [01]:\d\d\b"
    if re.findall(pattern, text) != data["marked_ranges"]:
        return None
    without_times = re.sub(pattern, "", text)
    frequency = re.escape(data["clip_frequency"]) + r" (?:four[- ]second )?clips?\b"
    remaining, matches = re.subn(frequency, "", without_times, flags=re.I)
    if matches != 1 or re.search(r"\d", remaining):
        return None
    lead, _, details = text.partition(". ")
    if (not details or len(lead) > 96 or not re.search(frequency, lead, re.I)
            or "possible signs of stuttering" not in lead.lower()):
        return None
    if re.search(r"\b(?:clear|smooth|uncertain|unclear|unsure|confident|certain|definite|normal|remaining|rest)\b", text, re.I):
        return None
    if data["flagged_clips"] and re.search(r"\b(?:no|none|never|not)\b", text, re.I):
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
