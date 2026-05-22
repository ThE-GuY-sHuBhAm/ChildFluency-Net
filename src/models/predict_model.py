# src/models/predict_model.py
"""
Evaluation Script — Full Evaluation + Ablation Study

What it does:
    1. Loads best trained model checkpoint
    2. Runs full evaluation: F1, AUC-ROC, classification report
    3. Runs LPE ablation — zeros out LPE features to measure
       how much the linguistic encoding contributes
    4. Saves all results to reports/
    5. Generates confusion matrix figure

Usage:
    python src/models/predict_model.py --checkpoint models/stage2_best.pt
    python src/models/predict_model.py --checkpoint models/stage1_best.pt
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

# ── Environment Detection ──────────────────────────────────────────────────
ON_KAGGLE = os.path.exists('/kaggle/working')

if ON_KAGGLE:
    CODE_DIR   = Path('/kaggle/input/childfluency-code')
    DATA_DIR   = Path('/kaggle/input/childfluency-data')
    OUTPUT_DIR = Path('/kaggle/working')
    NUM_WORKERS = 2
    sys.path.insert(0, str(CODE_DIR))
else:
    ROOT       = Path(__file__).resolve().parents[2]
    DATA_DIR   = ROOT / 'data'
    OUTPUT_DIR = ROOT / 'reports'
    NUM_WORKERS = 0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = OUTPUT_DIR / 'figures'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

from src.models.childfluency import ChildFluencyNet
from src.data.dataset        import UCLASSDataset, SEP28kDataset

# ── Load Params ────────────────────────────────────────────────────────────
if ON_KAGGLE:
    params_path = CODE_DIR / 'params.yaml'
else:
    params_path = Path(__file__).resolve().parents[2] / 'params.yaml'

with open(params_path) as f:
    params = yaml.safe_load(f)


# ── Path Remapping ─────────────────────────────────────────────────────────
def fix_paths(df: pd.DataFrame, col: str = 'file_path') -> pd.DataFrame:
    if not ON_KAGGLE:
        return df
    df = df.copy()
    def remap(p):
        p = str(p).replace('\\', '/')
        if '/data/' in p:
            rel = 'data/' + p.split('/data/')[-1]
        else:
            rel = Path(p).name
        return str(DATA_DIR / rel)
    df[col] = df[col].apply(remap)
    return df


# ── Load Model ─────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, device: str) -> ChildFluencyNet:
    model = ChildFluencyNet(
        wavlm_name   = params['model'].get('wavlm_name', 'microsoft/wavlm-large'),
        acoustic_dim = params['model']['acoustic_dim'],
        lpe_dim      = params['model']['lpe_dim'],
        hidden_dim   = params['model']['hidden_dim'],
        dropout      = params['model']['dropout']
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  Checkpoint epoch : {ckpt.get('epoch', 'N/A')}")
    print(f"  Checkpoint Val F1: {ckpt.get('val_f1', 'N/A'):.4f}")
    return model


# ── Run Evaluation ─────────────────────────────────────────────────────────
def run_evaluation(
    model      : ChildFluencyNet,
    loader     : DataLoader,
    device     : str,
    zero_lpe   : bool = False,
    label      : str  = "Full Model"
) -> dict:
    """
    Runs model on test set and returns all metrics.

    zero_lpe=True: replaces all LPE features with 0.5 (neutral)
                   This tests what happens without linguistic features
                   — the LPE ablation experiment
    """
    all_sld_probs  = []
    all_labels     = []
    all_embeddings = []

    with torch.no_grad():
        for batch in loader:
            audio  = batch['audio'].to(device)
            lpe    = batch['lpe_features'].to(device)
            labels = batch['binary_label'].cpu().numpy().astype(int)

            # LPE ablation — zero out linguistic features
            if zero_lpe:
                lpe = torch.full_like(lpe, 0.5)

            out   = model(audio, lpe)
            probs = torch.sigmoid(out['sld_logit']).cpu().numpy()
            embs  = out['embedding'].cpu().numpy()

            all_sld_probs.extend(probs.tolist())
            all_labels.extend(labels.tolist())
            all_embeddings.append(embs)

    probs  = np.array(all_sld_probs)
    labels = np.array(all_labels)
    preds  = (probs > 0.5).astype(int)

    f1  = f1_score(labels, preds, zero_division=0)
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0

    report = classification_report(
        labels, preds,
        target_names=['Fluent', 'Stutter'],
        zero_division=0
    )

    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    if zero_lpe:
        print(f"  (LPE zeroed out — acoustic only)")
    print(f"\n{report}")

    return {
        'label'      : label,
        'f1'         : float(f1),
        'auc'        : float(auc),
        'probs'      : probs,
        'labels'     : labels,
        'preds'      : preds,
        'embeddings' : np.vstack(all_embeddings)
    }


# ── Confusion Matrix Figure ────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, title, save_path):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Fluent', 'Stutter'],
        yticklabels=['Fluent', 'Stutter']
    )
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {save_path}")


# ── Ablation Table ─────────────────────────────────────────────────────────
def print_ablation_table(full_results, nolpe_results):
    """
    Prints the ablation table that goes into Table 2 of the paper.
    Tests the contribution of LPE by comparing full model vs acoustic only.
    """
    delta_f1  = full_results['f1']  - nolpe_results['f1']
    delta_auc = full_results['auc'] - nolpe_results['auc']

    print("\n" + "="*60)
    print("  ABLATION TABLE (Table 2 in paper)")
    print("="*60)
    print(f"  {'Model Variant':<35} {'F1':>6}  {'AUC':>6}")
    print(f"  {'-'*50}")
    print(f"  {'WavLM only (no LPE)':<35} "
          f"{nolpe_results['f1']:>6.4f}  {nolpe_results['auc']:>6.4f}")
    print(f"  {'WavLM + LPE (Full Model)':<35} "
          f"{full_results['f1']:>6.4f}  {full_results['auc']:>6.4f}")
    print(f"  {'-'*50}")
    print(f"  {'LPE contribution (ΔF1)':<35} {delta_f1:>+6.4f}  "
          f"{delta_auc:>+6.4f}")
    print("="*60)


# ── Main ───────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate ChildFluency-Net')
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint (stage1_best.pt or stage2_best.pt)'
    )
    return parser.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # ── Load model ──────────────────────────────────────────────────────────
    model = load_model(args.checkpoint, device)

    # ── Load test data ──────────────────────────────────────────────────────
    # Determine which manifest to use based on checkpoint name
    is_stage2 = 'stage2' in Path(args.checkpoint).name

    if is_stage2:
        if ON_KAGGLE:
            manifest = DATA_DIR / 'data/interim/stage2_train.csv'
            lpe_dir  = str(DATA_DIR / 'data/processed/lpe_features')
        else:
            manifest = DATA_DIR / 'interim/stage2_train.csv'
            lpe_dir  = str(DATA_DIR / 'processed/lpe_features')

        df  = fix_paths(pd.read_csv(manifest))
        df.to_csv('/tmp/eval_manifest.csv', index=False)

        # Use last 15% as held-out test set (same seed as training split)
        test_n = int(0.15 * len(df))
        test_df = df.tail(test_n).reset_index(drop=True)
        test_df.to_csv('/tmp/test_manifest.csv', index=False)

        test_ds = UCLASSDataset(
            manifest_csv = '/tmp/test_manifest.csv',
            lpe_dir      = lpe_dir
        )
    else:
        # Stage 1 evaluation on SEP-28k test split
        if ON_KAGGLE:
            manifest = DATA_DIR / 'data/interim/stage1_train.csv'
        else:
            manifest = DATA_DIR / 'interim/stage1_train.csv'

        df  = fix_paths(pd.read_csv(manifest))
        test_n  = int(0.15 * len(df))
        test_df = df.tail(test_n).reset_index(drop=True)
        test_df.to_csv('/tmp/test_manifest.csv', index=False)
        test_ds = SEP28kDataset('/tmp/test_manifest.csv')

    test_loader = DataLoader(
        test_ds,
        batch_size  = 32,
        shuffle     = False,
        num_workers = NUM_WORKERS
    )
    print(f"\nTest set: {len(test_ds):,} samples")

    # ── Full model evaluation ───────────────────────────────────────────────
    full_results = run_evaluation(
        model, test_loader, device,
        zero_lpe = False,
        label    = "Full Model (WavLM + LPE)"
    )

    # ── LPE ablation ────────────────────────────────────────────────────────
    nolpe_results = run_evaluation(
        model, test_loader, device,
        zero_lpe = True,
        label    = "Acoustic Only (WavLM, no LPE)"
    )

    # ── Ablation table ──────────────────────────────────────────────────────
    print_ablation_table(full_results, nolpe_results)

    # ── Confusion matrix figures ────────────────────────────────────────────
    plot_confusion_matrix(
        full_results['labels'],
        full_results['preds'],
        title     = 'Full Model (WavLM + LPE)',
        save_path = str(FIGURES_DIR / 'confusion_full.png')
    )
    plot_confusion_matrix(
        nolpe_results['labels'],
        nolpe_results['preds'],
        title     = 'Acoustic Only (no LPE)',
        save_path = str(FIGURES_DIR / 'confusion_nolpe.png')
    )

    # ── Save results JSON ───────────────────────────────────────────────────
    results_path = OUTPUT_DIR / 'final_metrics.json'
    results = {
        'checkpoint'   : args.checkpoint,
        'test_samples' : len(test_ds),
        'full_model'   : {
            'f1'  : full_results['f1'],
            'auc' : full_results['auc']
        },
        'acoustic_only': {
            'f1'  : nolpe_results['f1'],
            'auc' : nolpe_results['auc']
        },
        'lpe_delta_f1' : full_results['f1'] - nolpe_results['f1'],
        'lpe_delta_auc': full_results['auc'] - nolpe_results['auc']
    }

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved → {results_path}")
    print(f"Figures saved → {FIGURES_DIR}/")

    print(f"\n{'='*55}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*55}")
    print(f"  Full model F1  : {full_results['f1']:.4f}")
    print(f"  Full model AUC : {full_results['auc']:.4f}")
    print(f"  LPE contribution: ΔF1 = "
          f"{full_results['f1']-nolpe_results['f1']:+.4f}")
    print(f"{'='*55}")