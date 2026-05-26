# src/data/segment.py
"""
DVC Stage 2 — segment

Slices long UCLASS recordings (1-17 min) into overlapping 4-second windows.
Speaker-level stutter label propagates to all windows from that speaker.

Input  : data/interim/uclass_manifest.csv
Output : data/processed/segments/uclass/   (individual .wav files)
         reports/segment_stats.json
"""

import json
import yaml
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
MANIFEST_IN = ROOT / "data" / "interim" / "uclass_manifest.csv"
SEG_OUT_DIR = ROOT / "data" / "processed" / "segments" / "uclass"
REPORTS_DIR = ROOT / "reports"

SEG_OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load params ───────────────────────────────────────────────────────────────
with open(PARAMS_PATH) as f:
    params = yaml.safe_load(f)

TARGET_SR   = params["data"]["target_sr"]    # 16000
WINDOW_SEC  = params["data"]["window_sec"]   # 4.0
STRIDE_SEC  = params["data"]["stride_sec"]   # 2.0
MIN_RMS     = params["data"]["min_rms"]      # 0.001


def segment_recording(wav_path: Path, speaker_id: str, label: int,
                      release: int) -> list:
    """
    Slice one UCLASS recording into overlapping windows.
    Returns list of segment metadata dicts.
    """
    try:
        audio, sr = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [!] Failed to load {wav_path.name}: {e}")
        return []

    window_samples = int(WINDOW_SEC * TARGET_SR)
    stride_samples = int(STRIDE_SEC * TARGET_SR)

    segments = []
    seg_idx  = 0
    start    = 0

    while start + window_samples <= len(audio):
        segment = audio[start : start + window_samples]

        # Skip near-silent segments
        rms = float(np.sqrt(np.mean(segment ** 2)))
        if rms < MIN_RMS:
            start += stride_samples
            continue

        # Build output filename
        rec_stem = wav_path.stem.replace(".audio", "")
        seg_name = f"{rec_stem}_r{release}_{seg_idx:04d}.wav"
        seg_path = SEG_OUT_DIR / seg_name

        # Save segment
        sf.write(str(seg_path), segment, TARGET_SR)

        segments.append({
            "file_path":   str(seg_path),
            "parent_file": str(wav_path),
            "speaker_id":  speaker_id,
            "release":     release,
            "start_time":  round(start / TARGET_SR, 3),
            "end_time":    round((start + window_samples) / TARGET_SR, 3),
            "label":       label,
            "dataset":     "uclass"
        })

        start   += stride_samples
        seg_idx += 1

    return segments


def main():
    manifest = pd.read_csv(MANIFEST_IN)
    print(f"Loaded UCLASS manifest: {len(manifest)} recordings")
    print(f"Output dir: {SEG_OUT_DIR}")
    print(f"Window: {WINDOW_SEC}s | Stride: {STRIDE_SEC}s | SR: {TARGET_SR}Hz\n")

    all_segments  = []
    failed        = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest),
                       desc="Segmenting"):
        segs = segment_recording(
            wav_path   = Path(row["file_path"]),
            speaker_id = str(row["speaker_id"]),
            label      = int(row["label"]),
            release    = int(row["release"])
        )

        if not segs:
            failed.append(row["file_path"])
        all_segments.extend(segs)

    # ── Save segments manifest ────────────────────────────────────────────────
    df_segs = pd.DataFrame(all_segments)
    seg_manifest_path = ROOT / "data" / "interim" / "uclass_segments.csv"
    df_segs.to_csv(seg_manifest_path, index=False)

    # ── Stats ─────────────────────────────────────────────────────────────────
    avg_per_recording = len(df_segs) / max(len(manifest) - len(failed), 1)

    stats = {
        "total_segments":       len(df_segs),
        "recordings_processed": len(manifest) - len(failed),
        "recordings_failed":    len(failed),
        "avg_segments_per_rec": round(avg_per_recording, 1),
        "output_dir":           str(SEG_OUT_DIR)
    }

    with open(REPORTS_DIR / "segment_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Segmentation Complete")
    print(f"{'='*50}")
    print(f"  Total segments     : {stats['total_segments']:,}")
    print(f"  Recordings done    : {stats['recordings_processed']}")
    print(f"  Recordings failed  : {stats['recordings_failed']}")
    print(f"  Avg segs/recording : {stats['avg_segments_per_rec']}")
    print(f"  Segments manifest  : {seg_manifest_path}")
    print(f"{'='*50}")

    if failed:
        print(f"\n  Failed files:")
        for f in failed:
            print(f"    - {f}")


if __name__ == "__main__":
    main()