# src/data/augment.py
"""
DVC Stage 3 — augment

Pitch-shifts SEP-28k adult clips upward to approximate child vocal tract.

  Children F0 : ~250-300 Hz
  Adult F0    : ~120-180 Hz
  Shift       : +4 to +8 semitones (random per clip)

The disfluency event is a TEMPORAL pattern (repetition, block, prolongation)
and is fully preserved under pitch shifting — only frequency changes.

Input  : data/interim/sep28k_manifest.csv
Output : data/processed/sep28k_augmented/   (pitch-shifted .wav clips)
         data/interim/sep28k_augmented_manifest.csv
         reports/augment_stats.json

Uses multiprocessing for speed — i7 12700H has 12 cores, runs ~10-15 mins.
"""

import json
import yaml
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
MANIFEST_IN = ROOT / "data" / "interim" / "sep28k_manifest.csv"
AUG_OUT_DIR = ROOT / "data" / "processed" / "sep28k_augmented"
REPORTS_DIR = ROOT / "reports"

AUG_OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load params ───────────────────────────────────────────────────────────────
with open(PARAMS_PATH) as f:
    params = yaml.safe_load(f)

TARGET_SR        = params["data"]["target_sr"]
PITCH_STEPS_LOW  = params["augment"]["pitch_steps_low"]
PITCH_STEPS_HIGH = params["augment"]["pitch_steps_high"]


def process_one_clip(args: tuple) -> dict | None:
    """
    Worker function — pitch shifts one clip and saves it.
    Returns metadata dict or None on failure.
    Runs in a separate process (multiprocessing).
    """
    row_dict, aug_out_dir_str = args
    aug_out_dir = Path(aug_out_dir_str)

    src_path  = Path(row_dict["file_path"])
    out_name  = f"aug_{src_path.name}"
    out_path  = aug_out_dir / out_name

    # Skip if already done (allows resuming interrupted runs)
    if out_path.exists():
        result = dict(row_dict)
        result["file_path"] = str(out_path)
        result["dataset"]   = "sep28k_augmented"
        return result

    try:
        audio, sr = librosa.load(str(src_path), sr=TARGET_SR, mono=True)

        # Random shift within range for variety across clips
        n_steps = np.random.uniform(PITCH_STEPS_LOW, PITCH_STEPS_HIGH)
        shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

        sf.write(str(out_path), shifted, TARGET_SR)

        result = dict(row_dict)
        result["file_path"] = str(out_path)
        result["dataset"]   = "sep28k_augmented"
        return result

    except Exception as e:
        return None


def main():
    manifest = pd.read_csv(MANIFEST_IN)
    print(f"SEP-28k manifest loaded : {len(manifest)} clips")
    print(f"Output dir              : {AUG_OUT_DIR}")
    print(f"Pitch shift range       : +{PITCH_STEPS_LOW} to +{PITCH_STEPS_HIGH} semitones")
    print(f"Target SR               : {TARGET_SR} Hz\n")

    # Prepare args for each worker
    args_list = [
        (row.to_dict(), str(AUG_OUT_DIR))
        for _, row in manifest.iterrows()
    ]

    results  = []
    failed   = 0

    # Use 8 workers — leaves cores free for OS
    # i7 12700H: 12P + 4E cores, plenty of headroom
    n_workers = min(8, len(args_list))
    print(f"Processing with {n_workers} parallel workers...\n")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_one_clip, args): args
                   for args in args_list}

        with tqdm(total=len(futures), desc="Augmenting") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    results.append(result)
                else:
                    failed += 1
                pbar.update(1)

    # ── Save augmented manifest ───────────────────────────────────────────────
    df_aug = pd.DataFrame(results)
    aug_manifest_path = ROOT / "data" / "interim" / "sep28k_augmented_manifest.csv"
    df_aug.to_csv(aug_manifest_path, index=False)

    # ── Stats ─────────────────────────────────────────────────────────────────
    stats = {
        "total_augmented":   len(df_aug),
        "failed":            failed,
        "pitch_range":       f"+{PITCH_STEPS_LOW} to +{PITCH_STEPS_HIGH} semitones",
        "original_clips":    len(manifest),
        "sld_augmented":     int((df_aug["sld_label"] == 1).sum()),
        "od_augmented":      int((df_aug["od_label"] == 1).sum()),
        "fluent_augmented":  int((df_aug["binary_label"] == 0).sum())
    }

    with open(REPORTS_DIR / "augment_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Augmentation Complete")
    print(f"{'='*55}")
    print(f"  Augmented clips  : {stats['total_augmented']:,}")
    print(f"  Failed           : {stats['failed']}")
    print(f"  SLD augmented    : {stats['sld_augmented']:,}")
    print(f"  OD  augmented    : {stats['od_augmented']:,}")
    print(f"  Fluent augmented : {stats['fluent_augmented']:,}")
    print(f"\n  Stage 1 training set size:")
    print(f"  Original + Augmented = {len(manifest):,} + {len(df_aug):,} = {len(manifest)+len(df_aug):,} clips")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()