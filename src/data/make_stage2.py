# src/data/make_stage2.py
"""
Creates Stage 2 training manifest.

Two tasks:
    1. Convert CommonVoice teens .mp3 → 16kHz mono .wav
       (selects 25,000 from 77,561 to balance against UCLASS)

    2. Combine UCLASS segments (label=1) + teens clips (label=0)
       into stage2_train.csv

Input:
    data/raw/commonvoice_teens/      ← 77,561 .mp3 files
    data/interim/uclass_segments.csv ← 22,363 UCLASS segment paths

Output:
    data/raw/commonvoice_teens_wav/  ← converted .wav files
    data/interim/stage2_train.csv    ← final Stage 2 manifest

Class balance target:
    UCLASS stuttering children : 22,363  (label=1)
    CommonVoice teens fluent   : 25,000  (label=0)
    Total                      : 47,363
"""

import os
import json
import random
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[2]
TEENS_IN     = ROOT / "data" / "raw" / "commonvoice_teens"
TEENS_OUT    = ROOT / "data" / "raw" / "commonvoice_teens_wav"
INTERIM      = ROOT / "data" / "interim"
REPORTS      = ROOT / "reports"

TEENS_OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

TARGET_SR     = 16000
N_TEENS       = 25000    # clips to select — balances with 22,363 UCLASS
RANDOM_SEED   = 42
N_WORKERS     = 8


# ── Worker: convert one mp3 → wav ─────────────────────────────────────────
def convert_one(args: tuple):
    """
    Converts a single .mp3 to 16kHz mono .wav.
    Returns (out_path, True) on success, (mp3_path, False) on failure.
    Skips if output already exists.
    """
    mp3_path, out_dir_str = args
    mp3_path = Path(mp3_path)
    out_path = Path(out_dir_str) / (mp3_path.stem + ".wav")

    if out_path.exists():
        return str(out_path), True

    try:
        audio, _ = librosa.load(str(mp3_path), sr=TARGET_SR, mono=True)

        # Skip silent clips
        if np.abs(audio).mean() < 0.001:
            return str(mp3_path), False

        sf.write(str(out_path), audio, TARGET_SR)
        return str(out_path), True

    except Exception:
        return str(mp3_path), False


# ── Step 1: Convert mp3 → wav ──────────────────────────────────────────────
def convert_teens(teens_dir: Path, out_dir: Path, n_select: int) -> list:
    """
    Randomly selects n_select .mp3 files from teens_dir,
    converts them to 16kHz mono .wav in out_dir.
    Returns list of successful output .wav paths.
    """
    all_mp3 = list(teens_dir.glob("*.mp3"))
    if not all_mp3:
        raise FileNotFoundError(
            f"No .mp3 files found in {teens_dir}\n"
            f"Make sure CommonVoice teens clips are at: {teens_dir}"
        )

    print(f"CommonVoice teens .mp3 found : {len(all_mp3):,}")
    print(f"Selecting                    : {n_select:,}")
    print(f"Output dir                   : {out_dir}\n")

    random.seed(RANDOM_SEED)
    selected = random.sample(all_mp3, min(n_select, len(all_mp3)))

    # Check how many are already converted
    already_done = sum(
        1 for mp3 in selected
        if (out_dir / (mp3.stem + ".wav")).exists()
    )
    if already_done > 0:
        print(f"Already converted: {already_done:,} (skipping these)")

    args_list = [(str(mp3), str(out_dir)) for mp3 in selected]

    successful = []
    failed     = 0

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(convert_one, args): args
                   for args in args_list}

        with tqdm(total=len(futures), desc="Converting mp3 → wav") as pbar:
            for future in as_completed(futures):
                result_path, success = future.result()
                if success:
                    successful.append(result_path)
                else:
                    failed += 1
                pbar.update(1)

    print(f"\nConversion complete:")
    print(f"  Successful : {len(successful):,}")
    print(f"  Failed     : {failed:,}")

    return successful


# ── Step 2: Build Stage 2 manifest ────────────────────────────────────────
def make_stage2_manifest(wav_paths: list) -> pd.DataFrame:
    """
    Combines UCLASS segments (label=1) + teens clips (label=0)
    into stage2_train.csv.
    """
    # ── UCLASS segments (positive class — stuttering children) ──
    uclass_df = pd.read_csv(INTERIM / "uclass_segments.csv")
    uclass_df["binary_label"] = 1
    uclass_df["sld_label"]    = -1   # no segment-level SLD label for UCLASS
    uclass_df["od_label"]     = -1   # no segment-level OD label for UCLASS
    uclass_df["dataset"]      = "uclass"
    uclass_df["source"]       = "uclass_stuttering_children"

    # Keep only necessary columns
    uclass_keep = ["file_path", "speaker_id", "start_time", "end_time",
                   "binary_label", "sld_label", "od_label",
                   "dataset", "source"]
    uclass_df = uclass_df[uclass_keep]

    # ── CommonVoice teens (negative class — fluent teens) ──
    teens_records = []
    for wav_path in wav_paths:
        clip_id = Path(wav_path).stem   # e.g., common_voice_en_102486
        teens_records.append({
            "file_path"    : wav_path,
            "speaker_id"   : clip_id,
            "start_time"   : 0.0,
            "end_time"     : -1.0,      # variable length clips
            "binary_label" : 0,
            "sld_label"    : 0,
            "od_label"     : 0,
            "dataset"      : "commonvoice_teens",
            "source"       : "commonvoice_fluent_teens"
        })

    teens_df = pd.DataFrame(teens_records)

    # ── Combine and shuffle ──
    combined = pd.concat([uclass_df, teens_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    out_path = INTERIM / "stage2_train.csv"
    combined.to_csv(out_path, index=False)

    print(f"\nStage 2 manifest saved → {out_path}")
    print(f"  Total samples     : {len(combined):,}")
    print(f"  UCLASS (label=1)  : {(combined['binary_label']==1).sum():,}")
    print(f"  Teens  (label=0)  : {(combined['binary_label']==0).sum():,}")
    print(f"  Class balance     : "
          f"{(combined['binary_label']==0).sum()/len(combined)*100:.1f}% fluent / "
          f"{(combined['binary_label']==1).sum()/len(combined)*100:.1f}% stuttering")

    return combined


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  make_stage2.py — Stage 2 Data Preparation")
    print("=" * 55 + "\n")

    # Step 1: Convert
    wav_paths = convert_teens(TEENS_IN, TEENS_OUT, N_TEENS)

    if len(wav_paths) < 1000:
        print(f"\nWARNING: Only {len(wav_paths)} clips converted successfully.")
        print("Check that .mp3 files are in:")
        print(f"  {TEENS_IN}")
        exit(1)

    # Step 2: Manifest
    df = make_stage2_manifest(wav_paths)

    # Step 3: Stats report
    stats = {
        "uclass_segments"   : int((df["binary_label"] == 1).sum()),
        "teens_clips"       : int((df["binary_label"] == 0).sum()),
        "total"             : len(df),
        "teens_converted"   : len(wav_paths),
        "teens_input_dir"   : str(TEENS_IN),
        "teens_output_dir"  : str(TEENS_OUT)
    }

    with open(REPORTS / "stage2_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Stage 2 preparation complete")
    print(f"{'='*55}")
    print(f"  stage2_train.csv → data/interim/")
    print(f"  Teens WAVs       → data/raw/commonvoice_teens_wav/")
    print(f"{'='*55}")