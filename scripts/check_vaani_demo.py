"""Run a no-dataset smoke test against the local Render preview."""
import json
import math
import struct
import time
from urllib.request import build_opener, ProxyHandler, Request


URL = "http://127.0.0.1:8010"
http = build_opener(ProxyHandler({}))


def check():
    with http.open(URL + "/ready", timeout=10) as r:
        assert json.load(r)["model_loaded"]
    with http.open(URL + "/model/info", timeout=10) as r:
        info = json.load(r)
        assert info["public_demo"] and (info.get("detector") == "M9 Guarded" or info.get("epoch") == 24)
        print("Ready on", info["device"])
    with http.open(URL, timeout=10) as r:
        assert b"Vaani" in r.read()
    tone = b"".join(struct.pack("<h", int(8000 * math.sin(i * math.tau * 330 / 16000)
                                         + 2000 * math.sin(i * math.tau * 610 / 16000)))
                    for i in range(16000))
    for seconds in dict.fromkeys([4, info["max_seconds"], min(8, info["max_seconds"])]):
        request = Request(URL + "/predict", data=tone * seconds, headers={
            "Content-Type": "application/octet-stream", "X-Vaani-Consent": "adult-sample",
            "Origin": URL,
        })
        start = time.monotonic()
        with http.open(request, timeout=300) as r:
            result = json.load(r)
        assert result["filename"] == "sample"
        assert result["n_windows_total"] == (seconds - 4) // 2 + 1
        assert all(0 <= w["sld_prob"] <= 1 for w in result["window_scores"])
        print(f"{seconds}s clip, {result['n_windows_total']} windows, {time.monotonic()-start:.2f}s elapsed",
              flush=True)


if __name__ == "__main__":
    check()
