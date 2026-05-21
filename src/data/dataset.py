# src/data/dataset.py
"""
PyTorch Dataset Classes

Two datasets for two training stages:

    SEP28kDataset  → Stage 1 pretraining on adult stuttering data
                     Loads 3-sec SEP-28k clips + neutral LPE (0.5 defaults)
                     Has SLD/OD labels from SEP-28k annotations

    UCLASSDataset  → Stage 2 pediatric fine-tuning
                     Loads 4-sec UCLASS segments + real LPE (.npy files)
                     Has binary stutter/fluent labels
"""

import torch
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
from torch.utils.data import Dataset
from typing import Optional


# ── Shared utility ─────────────────────────────────────────────────────────

def load_audio(
    path       : str,
    target_sr  : int = 16000,
    n_samples  : int = 64000   # 4 seconds at 16kHz
) -> np.ndarray:
    """
    Load a .wav file, resample to target_sr, pad or trim to n_samples.
    Returns float32 numpy array of shape [n_samples].
    Never raises — returns zeros on failure.
    """
    try:
        audio, _ = librosa.load(path, sr=target_sr, mono=True)
    except Exception:
        return np.zeros(n_samples, dtype=np.float32)

    # Trim or pad to exact length
    if len(audio) >= n_samples:
        return audio[:n_samples].astype(np.float32)
    else:
        return np.pad(audio, (0, n_samples - len(audio))).astype(np.float32)


# ── Dataset 1: SEP-28k (Stage 1) ───────────────────────────────────────────

class SEP28kDataset(Dataset):
    """
    Loads SEP-28k adult stuttering clips for Stage 1 pretraining.

    LPE features are all set to 0.5 (neutral) because:
    - SEP-28k clips are 3-second podcast extracts with no transcripts
    - Stage 1 goal is to teach the acoustic branch what disfluency
      sounds like — LPE is not critical here
    - LPE learns its real job in Stage 2 on UCLASS with real features

    Labels:
        sld_label    : 1 if Block/Prolongation/SoundRep >= 2 annotators
        od_label     : 1 if WordRep/Interjection >= 2 annotators
        binary_label : 0 if fluent, 1 if any disfluency
    """

    def __init__(
        self,
        manifest_csv : str,
        target_sr    : int = 16000,
        n_samples    : int = 48000   # 3 seconds for SEP-28k clips
    ):
        self.df       = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.target_sr = target_sr
        self.n_samples = n_samples

        print(f"SEP28kDataset loaded: {len(self.df):,} clips")
        print(f"  SLD clips    : {(self.df['sld_label']==1).sum():,}")
        print(f"  OD  clips    : {(self.df['od_label']==1).sum():,}")
        print(f"  Fluent clips : {(self.df['binary_label']==0).sum():,}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row   = self.df.iloc[idx]
        audio = load_audio(row["file_path"], self.target_sr, self.n_samples)

        # Neutral LPE — all features at 0.5 (middle of [0,1] range)
        lpe = np.full(6, 0.5, dtype=np.float32)

        return {
            "audio"        : torch.from_numpy(audio),
            "lpe_features" : torch.from_numpy(lpe),
            "sld_label"    : torch.tensor(float(row.get("sld_label", 0))),
            "od_label"     : torch.tensor(float(row.get("od_label",  0))),
            "binary_label" : torch.tensor(float(row.get("binary_label", 0)))
        }


# ── Dataset 2: UCLASS (Stage 2) ────────────────────────────────────────────

class UCLASSDataset(Dataset):
    """
    Loads UCLASS 4-second segments + real LPE features for Stage 2.

    LPE files are pre-computed .npy files saved by build_features.py.
    If a .npy file is missing, falls back to neutral 0.5 features
    (this should not happen if build_features.py completed successfully).

    Labels:
        binary_label : 1 for all UCLASS segments (all are stuttering children)
                       0 for fluent class (CommonVoice teens or FluencyBank)
    """

    def __init__(
        self,
        manifest_csv : str,
        lpe_dir      : Optional[str] = None,
        target_sr    : int = 16000,
        n_samples    : int = 64000   # 4 seconds
    ):
        self.df        = pd.read_csv(manifest_csv).reset_index(drop=True)
        self.lpe_dir   = Path(lpe_dir) if lpe_dir else None
        self.target_sr = target_sr
        self.n_samples = n_samples

        # Count class balance
        pos = (self.df["binary_label"] == 1).sum()
        neg = (self.df["binary_label"] == 0).sum()

        print(f"UCLASSDataset loaded: {len(self.df):,} segments")
        print(f"  Stuttering (pos) : {pos:,}")
        print(f"  Fluent     (neg) : {neg:,}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row   = self.df.iloc[idx]
        audio = load_audio(row["file_path"], self.target_sr, self.n_samples)

        # Load real LPE features if available
        lpe = np.full(6, 0.5, dtype=np.float32)   # default
        if self.lpe_dir is not None:
            seg_stem = Path(row["file_path"]).stem
            lpe_path = self.lpe_dir / f"{seg_stem}_lpe.npy"
            if lpe_path.exists():
                lpe = np.load(str(lpe_path))

        return {
            "audio"        : torch.from_numpy(audio),
            "lpe_features" : torch.from_numpy(lpe),
            "binary_label" : torch.tensor(float(row["binary_label"])),
            "speaker_id"   : str(row.get("speaker_id", "")),
            "start_time"   : float(row.get("start_time", 0.0))
        }