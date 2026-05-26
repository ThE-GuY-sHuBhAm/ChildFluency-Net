# src/features/build_features.py
"""
DVC Stage 5 — build_features (LPE Computation)

For every UCLASS segment, computes 6 Linguistic Position Encoding
features using WhisperX transcription + spaCy parsing.

Why: Stuttering is not acoustically random — it occurs more on
     sentence-initial positions, content words, longer/rarer words,
     and near clause boundaries. LPE explicitly encodes these biases.

Features per segment (6 scalars, all in [0,1]):
    0: sentence position       (0=initial=high risk, 1=final=low risk)
    1: word class              (1=content, 0=function)
    2: syllable count          (normalized, max 6)
    3: clause boundary prox.   (1=near boundary=high planning load)
    4: word rarity             (1=rare=high risk, 0=common)
    5: MLU                     (sentence length normalized to 20 words)

Input  : data/interim/uclass_manifest.csv    (full recordings)
         data/interim/uclass_segments.csv    (segment windows)
Output : data/processed/lpe_features/        (.npy per segment)
         reports/lpe_stats.json

Runtime: ~3-4 hours on GPU. Run overnight.
"""

import json
import yaml
import whisperx
import spacy
import syllapy
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from wordfreq import word_frequency

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
MANIFEST    = ROOT / "data" / "interim" / "uclass_manifest.csv"
SEGMENTS    = ROOT / "data" / "interim" / "uclass_segments.csv"
LPE_OUT     = ROOT / "data" / "processed" / "lpe_features"
REPORTS     = ROOT / "reports"

LPE_OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# ── Load params ────────────────────────────────────────────────────────────
with open(PARAMS_PATH) as f:
    params = yaml.safe_load(f)
TARGET_SR = params["data"]["target_sr"]

# ── NLP setup ──────────────────────────────────────────────────────────────
nlp = spacy.load("en_core_web_sm")

# POS tag groups
CONTENT_POS  = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
CLAUSE_DEPS  = {"mark", "cc"}
CLAUSE_PUNCT = {",", ";", "because", "that", "which", "and", "but", "or"}


# ── LPE Feature Extraction ─────────────────────────────────────────────────
def compute_lpe(transcript: str,
                word_timestamps: list,
                window_start: float,
                window_end: float) -> np.ndarray:
    """
    Compute 6 LPE features for one 4-second window.

    Args:
        transcript      : full recording transcript string
        word_timestamps : [{'word': str, 'start': float, 'end': float}, ...]
        window_start    : start of segment in seconds
        window_end      : end of segment in seconds

    Returns:
        np.array of shape [6], dtype float32
    """
    features = np.full(6, 0.5, dtype=np.float32)  # neutral default

    # Words falling within this window
    window_words = [
        w for w in word_timestamps
        if w.get("start", 0) >= window_start
        and w.get("end", 0) <= window_end
        and w.get("word", "").strip()
    ]

    if not window_words:
        return features

    # Parse transcript (cap at 2000 chars for speed)
    doc       = nlp(transcript[:2000])
    sentences = list(doc.sents)

    per_word = []
    for winfo in window_words:
        word_text = winfo["word"].lower().strip(".,!?\"'")
        if not word_text:
            continue

        wf = np.zeros(6, dtype=np.float32)

        # ── Feature 0: Sentence position ─────────────────────────────────
        for sent in sentences:
            toks = [t.text.lower() for t in sent if not t.is_punct]
            if word_text in toks:
                idx   = toks.index(word_text)
                wf[0] = idx / max(len(toks) - 1, 1)
                break

        # ── Feature 1: Word class (content vs function) ───────────────────
        for tok in doc:
            if tok.text.lower() == word_text:
                wf[1] = 1.0 if tok.pos_ in CONTENT_POS else 0.0
                break

        # ── Feature 2: Syllable count (normalised to max 6) ───────────────
        try:
            n_syl = syllapy.count(word_text)
            wf[2] = min(n_syl / 6.0, 1.0)
        except Exception:
            wf[2] = 0.3

        # ── Feature 3: Clause boundary proximity ─────────────────────────
        min_dist = 100
        for tok in doc:
            is_clause = (tok.dep_ in CLAUSE_DEPS or
                         tok.text.lower() in CLAUSE_PUNCT)
            if is_clause:
                for i, t in enumerate(doc):
                    if t.text.lower() == word_text:
                        min_dist = min(min_dist, abs(tok.i - i))
                        break
        wf[3] = 1.0 - min(min_dist / 10.0, 1.0)

        # ── Feature 4: Word rarity ────────────────────────────────────────
        freq  = word_frequency(word_text, "en", minimum=1e-7)
        lfreq = np.log10(freq)           # range ~ [-7, -1]
        wf[4] = np.clip(1.0 - (lfreq + 7) / 6.0, 0.0, 1.0)

        # ── Feature 5: MLU (sentence length proxy) ────────────────────────
        for sent in sentences:
            toks = [t for t in sent if not t.is_punct]
            if any(t.text.lower() == word_text for t in toks):
                wf[5] = min(len(toks) / 20.0, 1.0)
                break

        per_word.append(wf)

    if per_word:
        features = np.mean(per_word, axis=0).astype(np.float32)

    return features


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    import warnings
    import torch
    warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
    warnings.filterwarnings("ignore", category=UserWarning, module="whisperx")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device       : {device}")
    print(f"LPE out dir  : {LPE_OUT}\n")

    print("Loading WhisperX large-v2...")
    asr_model = whisperx.load_model(
        "large-v2",
        device=device,
        compute_type="float16" if device == "cuda" else "int8",
        language="en"          # ← force English here too
    )
    align_model, meta = whisperx.load_align_model(
        language_code="en", device=device
    )
    print("WhisperX loaded.\n")

    recordings  = pd.read_csv(MANIFEST)
    segments_df = pd.read_csv(SEGMENTS)
    seg_by_parent = segments_df.groupby("parent_file")

    done    = 0
    skipped = 0
    failed_recordings = []

    for _, rec_row in tqdm(recordings.iterrows(),
                           total=len(recordings),
                           desc="Transcribing recordings"):

        parent_path = rec_row["file_path"]

        if parent_path not in seg_by_parent.groups:
            continue
        rec_segments = seg_by_parent.get_group(parent_path)

        all_exist = all(
            (LPE_OUT / f"{Path(row['file_path']).stem}_lpe.npy").exists()
            for _, row in rec_segments.iterrows()
        )
        if all_exist:
            skipped += len(rec_segments)
            continue

        try:
            audio  = whisperx.load_audio(parent_path)
            result = asr_model.transcribe(
                audio,
                batch_size=4,
                language="en"      # ← force English on every recording
            )
            result = whisperx.align(
                result["segments"], align_model,
                meta, audio, device,
                return_char_alignments=False
            )
        except Exception as e:
            print(f"\n[!] Failed: {Path(parent_path).name}: {e}")
            failed_recordings.append(parent_path)
            for _, seg_row in rec_segments.iterrows():
                lpe_path = LPE_OUT / f"{Path(seg_row['file_path']).stem}_lpe.npy"
                np.save(str(lpe_path), np.full(6, 0.5, dtype=np.float32))
            continue

        word_timestamps = []
        full_transcript = ""

        for seg in result.get("segments", []):
            full_transcript += seg.get("text", "") + " "
            for w in seg.get("words", []):
                if w.get("word", "").strip():
                    word_timestamps.append({
                        "word":  w.get("word", ""),
                        "start": w.get("start", 0.0),
                        "end":   w.get("end", 0.0)
                    })

        full_transcript = full_transcript.strip()

        for _, seg_row in rec_segments.iterrows():
            lpe_path = LPE_OUT / f"{Path(seg_row['file_path']).stem}_lpe.npy"

            if lpe_path.exists():
                done += 1
                continue

            lpe = compute_lpe(
                transcript      = full_transcript,
                word_timestamps = word_timestamps,
                window_start    = float(seg_row["start_time"]),
                window_end      = float(seg_row["end_time"])
            )

            np.save(str(lpe_path), lpe)
            done += 1

    lpe_files = list(LPE_OUT.glob("*.npy"))
    stats = {
        "total_lpe_files":    len(lpe_files),
        "segments_processed": done,
        "segments_skipped":   skipped,
        "recordings_failed":  len(failed_recordings),
        "device_used":        device
    }

    with open(REPORTS / "lpe_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  LPE Computation Complete")
    print(f"{'='*55}")
    print(f"  LPE files created  : {len(lpe_files):,}")
    print(f"  Segments processed : {done:,}")
    print(f"  Skipped (existing) : {skipped:,}")
    print(f"  Recordings failed  : {len(failed_recordings)}")
    print(f"  Device used        : {device}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()