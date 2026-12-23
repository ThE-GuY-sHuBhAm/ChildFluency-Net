"""Generate reusable copy for the adult research demo, independent of inference."""

from http.client import HTTPSConnection
import json
import logging
import os
import re
from threading import Thread

log = logging.getLogger("uvicorn.error")
MODEL = "gemini-3.1-flash-lite"
HOST = "generativelanguage.googleapis.com"
# The same request is used on every start. No recording or request data enters it.
CASES = {
    "none": "No highlights. Invite the listener to replay any clip.",
    "single": "A single highlight. Invite them to replay the clip starting at {start}.",
    "separate": "Separated highlights. Invite them to begin with the first at {start}.",
    "run": "A run of {count} consecutive highlighted clips from {start} to {end}.",
    "all": "Every analyzed clip was highlighted. Invite them to start at {start}.",
}
# Only accept observations whose meaning matches a measured distribution.
TIMING = {
    "early": "All highlighted clips begin in the first half.",
    "late": "All highlighted clips begin in the second half.",
    "both": "Highlighted clips begin in both halves.",
}
PROMPT = """Write one brief listening suggestion for each hypothetical timeline in
an adult audio research demo. Use simple, warm English. Only talk about replaying
clips and the positions of highlights. Include the exact brace placeholders for
each case, once each, in the order given. For run, mention consecutive clips.
Use no digits, extra facts, markdown, or headings. No interpretation of speech,
health, causes or severity. Start with an imperative verb such as Replay, Listen, Begin, Review or Start.
Do not repeat what was detected. Only write a playback instruction.
Use the word clip or clips. Example for run: "Listen to {count} consecutive
clips from {start} to {end}." Example for none: "Replay any clip at your own pace."
For single, separate and all, refer to a highlighted clip at {start}. Use the exact phrase "highlighted clip".
Use one sentence with at most 100 ASCII characters, ending with a period. Return a JSON object with these keys and string values:
""" + json.dumps(CASES) + """
Also write one short, factual sentence for each of the following cases. For these
three only, describe the timing instead of giving instructions. Begin with
'Highlighted clips' or 'The highlighted clips' then 'start' or 'begin' then
'in the first half', 'in the second half' or 'in both halves' as appropriate.
You may end with 'of the recording'. No other facts. End with a period.
""" + json.dumps(TIMING)


def valid_line(name, line):
    if not isinstance(line, str) or not re.fullmatch(r"[A-Z][A-Za-z ,{}'-]{6,99}\.", line):
        return False
    if name in TIMING:
        when = {"early": "the first half", "late": "the second half", "both": "both halves"}[name]
        return bool(re.fullmatch(
            rf"(?:The highlighted|Highlighted) clips (?:start|begin) in {when}(?: of the recording)?\.", line
        ))
    tokens = r"\{[a-z]+\}"
    if re.findall(tokens, line) != re.findall(tokens, CASES[name]):
        return False
    # Accept only playback language. Facts and actual times come from the browser.
    words = re.sub(tokens, "", line[:-1]).lower().replace(",", " ").split()
    vocabulary = set((
        "a again an and any as at audio back back-to-back begin beginning between by can "
        "choose clip clips consecutive each end feel first for free from hear highlight "
        "highlighted highlights in listen listening marked of on own pace play playback playing "
        "please recording replay replaying review reviewing row section select starting "
        "start successive that the these this through time to together with would you your"
    ).split())
    if name == "all":
        vocabulary.add("every")
    if name == "single":
        vocabulary.update({"single", "one", "only"})
    if not set(words) <= vocabulary or not {"clip", "clips"}.intersection(words):
        return False
    if words[0] not in {"start", "begin", "listen", "play", "review", "replay", "choose", "select"}:
        return False
    if name == "none":
        return "any" in words and not any("highlight" in w or "marked" in w for w in words)
    if name == "run":
        return bool(re.search(r"consecutive|in a row|successive|back-to-back", line, re.I))
    return "highlighted clip" in line.lower() or "marked clip" in line.lower()


def generate(key):
    names = list(CASES) + list(TIMING)
    payload = {
        "contents": [{"parts": [{"text": PROMPT}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {name: {"type": "STRING"} for name in names},
                "required": names,
            },
            "maxOutputTokens": 600,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }
    conn = HTTPSConnection(HOST, timeout=10)
    try:
        conn.request("POST", f"/v1beta/models/{MODEL}:generateContent",
                     body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        response = conn.getresponse()
        if response.status != 200:
            log.warning("Report wording unavailable (HTTP %s). Using Vaani.", response.status)
            return {}
        candidate = json.loads(response.read(32768))["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            return {}
        lines = json.loads(candidate["content"]["parts"][0]["text"])
        return {name: lines[name] for name in names if valid_line(name, lines.get(name))}
    except Exception:
        # Never log a provider response, request headers or exception containing a secret.
        log.warning("Report wording unavailable. Using Vaani.")
        return {}
    finally:
        conn.close()


def prepare(state):
    """Only a server start can spend quota. Never delay readiness or prediction."""
    state.wording = {}
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return

    def fetch():
        state.wording = generate(key)
        log.info("Loaded %d Gemini report phrases.", len(state.wording))

    Thread(target=fetch, name="report-wording", daemon=True).start()
