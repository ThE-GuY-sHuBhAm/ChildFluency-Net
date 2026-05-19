# src/data/make_dataset.py
"""
DVC Stage 1 — make_manifests

Reads raw data folders and creates two manifest CSVs:
    data/interim/uclass_manifest.csv   — 289 UCLASS recordings
    data/interim/sep28k_manifest.csv   — SEP-28k clips with SLD/OD labels

Run:
    python src/data/make_dataset.py
"""

import pandas as pd
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
RAW  = ROOT / "data" / "raw"
OUT  = ROOT / "data" / "interim"
OUT.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. UCLASS Manifest
# ─────────────────────────────────────────────────────────────────────────────
def make_uclass_manifest() -> pd.DataFrame:
    """
    Walk UCLASS Release 1 and Release 2 folders.
    All UCLASS speakers are clinically confirmed stuttering children → label = 1

    Filename format : {Gender}_{SpeakerID}_{Age}_{Session}.audio.wav
    Example         : F_0050_10y09m_session1.audio.wav
    """
    records = []

    for release_num, folder_name in [(1, "uclass_release1"), (2, "uclass_release2")]:
        folder = RAW / folder_name
        if not folder.exists():
            print(f"[!] Not found: {folder}")
            continue

        wav_files = sorted(folder.glob("*.wav"))
        print(f"UCLASS Release {release_num}: {len(wav_files)} files found")

        for wav_path in wav_files:
            # stem = "F_0050_10y09m_session1.audio"
            # remove the trailing ".audio" part
            stem  = wav_path.stem.replace(".audio", "")
            parts = stem.split("_")

            gender     = parts[0] if len(parts) > 0 else "unknown"
            speaker_id = parts[1] if len(parts) > 1 else "unknown"
            age_str    = parts[2] if len(parts) > 2 else "unknown"
            session    = parts[3] if len(parts) > 3 else "unknown"

            records.append({
                "file_path":  str(wav_path),
                "speaker_id": speaker_id,
                "gender":     gender,
                "age_str":    age_str,
                "session":    session,
                "release":    release_num,
                "label":      1,           # all UCLASS = stuttering
                "dataset":    "uclass"
            })

    df = pd.DataFrame(records)
    out_path = OUT / "uclass_manifest.csv"
    df.to_csv(out_path, index=False)

    print(f"\nUCLASS manifest saved → {out_path}")
    print(f"  Total    : {len(df)}")
    print(f"  Release 1: {(df['release'] == 1).sum()}")
    print(f"  Release 2: {(df['release'] == 2).sum()}")
    print(f"  Speakers : {df['speaker_id'].nunique()} unique")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. SEP-28k Manifest
# ─────────────────────────────────────────────────────────────────────────────
def make_sep28k_manifest() -> pd.DataFrame:
    """
    Match SEP-28k_labels.csv rows to extracted .wav clips on disk.

    Clip filename format : {Show}_{EpId}_{ClipId}.wav
    Example              : HeStutters_0_0.wav

    Label logic (majority vote = at least 2 of 3 annotators agree):
        SLD (pathological) : Prolongation>=2  OR  Block>=2  OR  SoundRep>=2
        OD  (normal)       : WordRep>=2  OR  Interjection>=2
        Fluent             : NoStutteredWords>=2

    Quality filters (skip clip if):
        PoorAudioQuality>=2  OR  NoSpeech>=2  OR  Music>=2
    """
    labels_path = RAW / "metadata" / "SEP-28k_labels.csv"
    clips_dir   = RAW / "clips"

    df_labels = pd.read_csv(labels_path)
    print(f"\nSEP-28k labels CSV: {len(df_labels)} rows")

    # Build a set of clip filenames present on disk — O(1) lookup
    existing = {f.name for f in clips_dir.glob("*.wav")}
    print(f"Clips on disk     : {len(existing)}")

    records         = []
    skip_missing    = 0
    skip_quality    = 0
    skip_unclear    = 0

    for _, row in df_labels.iterrows():
        clip_name = f"{row['Show']}_{row['EpId']}_{row['ClipId']}.wav"

        # ── 1. File must exist ────────────────────────────────────────────────
        if clip_name not in existing:
            skip_missing += 1
            continue

        # ── 2. Quality filter ─────────────────────────────────────────────────
        if (row.get('PoorAudioQuality', 0) >= 2 or
                row.get('NoSpeech', 0) >= 2 or
                row.get('Music', 0) >= 2):
            skip_quality += 1
            continue

        # ── 3. Assign labels ──────────────────────────────────────────────────
        sld    = int(row.get('Prolongation', 0) >= 2 or
                     row.get('Block', 0) >= 2 or
                     row.get('SoundRep', 0) >= 2)

        od     = int(row.get('WordRep', 0) >= 2 or
                     row.get('Interjection', 0) >= 2)

        fluent = int(row.get('NoStutteredWords', 0) >= 2)

        # Skip clips with no clear majority label
        if not sld and not od and not fluent:
            skip_unclear += 1
            continue

        # Binary label: 0 = fluent, 1 = any disfluency
        binary = 0 if (fluent and not sld and not od) else 1

        records.append({
            "file_path":    str(clips_dir / clip_name),
            "show":         row['Show'],
            "ep_id":        row['EpId'],
            "clip_id":      row['ClipId'],
            "sld_label":    sld,
            "od_label":     od,
            "fluent":       fluent,
            "binary_label": binary,
            "dataset":      "sep28k"
        })

    df = pd.DataFrame(records)
    out_path = OUT / "sep28k_manifest.csv"
    df.to_csv(out_path, index=False)

    print(f"\nSEP-28k manifest saved → {out_path}")
    print(f"  Total kept          : {len(df)}")
    print(f"  Skipped (no file)   : {skip_missing}")
    print(f"  Skipped (quality)   : {skip_quality}")
    print(f"  Skipped (unclear)   : {skip_unclear}")
    print(f"\n  Label breakdown:")
    print(f"    SLD only  : {((df['sld_label']==1) & (df['od_label']==0)).sum()}")
    print(f"    OD  only  : {((df['sld_label']==0) & (df['od_label']==1)).sum()}")
    print(f"    SLD + OD  : {((df['sld_label']==1) & (df['od_label']==1)).sum()}")
    print(f"    Fluent    : {(df['binary_label']==0).sum()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Stage 1: Creating Manifests")
    print("=" * 55)

    uclass_df = make_uclass_manifest()
    sep28k_df = make_sep28k_manifest()

    print("\n" + "=" * 55)
    print("  COMPLETE SUMMARY")
    print("=" * 55)
    print(f"  UCLASS files   : {len(uclass_df)}")
    print(f"  SEP-28k clips  : {len(sep28k_df)}")
    print(f"  Manifests in   : data/interim/")
    print("=" * 55)