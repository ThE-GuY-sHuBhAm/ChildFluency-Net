# src/models/train_model.py
"""
Training Script — Stage 1 and Stage 2

Usage:
    python src/models/train_model.py --stage 1
    python src/models/train_model.py --stage 2
    python src/models/train_model.py --stage 1 --resume models/stage1_epoch_05.pt

Kaggle usage:
    python /kaggle/input/childfluency-code/src/models/train_model.py --stage 1

Stage 1: Pretrain on SEP-28k adult stuttering data
    Dataset  : stage1_train.csv (37,836 clips — original + augmented)
    Loss     : BCEWithLogitsLoss, multi-task SLD + 0.5 * OD
    Epochs   : 20
    Saves    : models/stage1_epoch_XX.pt every epoch
               models/stage1_best.pt when val F1 improves

Stage 2: Fine-tune on UCLASS pediatric data
    Dataset  : stage2_train.csv (UCLASS + fluent negatives)
    Loss     : BCEWithLogitsLoss, binary (SLD head only)
    Epochs   : 20
    Loads    : models/stage1_best.pt as starting point
    Saves    : models/stage2_epoch_XX.pt every epoch
               models/stage2_best.pt when val F1 improves
"""

import os
import sys
import json
import yaml
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score
import mlflow

# ── Environment Detection ──────────────────────────────────────────────────
ON_KAGGLE = os.path.exists('/kaggle/working')

if ON_KAGGLE:
    # On Kaggle: code uploaded as dataset, data uploaded as separate dataset
    CODE_DIR   = Path('/kaggle/input/childfluency-code')
    DATA_DIR   = Path('/kaggle/input/childfluency-data')
    OUTPUT_DIR = Path('/kaggle/working')
    NUM_WORKERS = 2
    sys.path.insert(0, str(CODE_DIR))
else:
    ROOT       = Path(__file__).resolve().parents[2]
    DATA_DIR   = ROOT / 'data'
    OUTPUT_DIR = ROOT / 'models'
    NUM_WORKERS = 0       # Windows: DataLoader fork issue with workers > 0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Imports (after path setup) ─────────────────────────────────────────────
from src.models.childfluency import ChildFluencyNet
from src.data.dataset        import SEP28kDataset, UCLASSDataset


# ── Path Remapping for Kaggle ──────────────────────────────────────────────
def fix_paths(df: pd.DataFrame, col: str = 'file_path') -> pd.DataFrame:
    """
    Remaps absolute local Windows paths to current environment paths.

    On Kaggle: C:\\Users\\...\\data\\processed\\segments\\uclass\\F_xxx.wav
               → /kaggle/input/childfluency-data/data/processed/segments/uclass/F_xxx.wav

    On local:  paths are already correct, no remapping needed.
    """
    if not ON_KAGGLE:
        return df

    df = df.copy()

    def remap(p):
        p = str(p).replace('\\', '/')
        # Find 'data/' in the path and take everything from there
        if '/data/' in p:
            rel = 'data/' + p.split('/data/')[-1]
        else:
            rel = Path(p).name
        return str(DATA_DIR / rel)

    df[col] = df[col].apply(remap)
    return df


# ── Load Params ────────────────────────────────────────────────────────────
if ON_KAGGLE:
    params_path = CODE_DIR / 'params.yaml'
else:
    params_path = Path(__file__).resolve().parents[2] / 'params.yaml'

with open(params_path) as f:
    params = yaml.safe_load(f)


# ── Optimizer with Differential Learning Rates ─────────────────────────────
def build_optimizer(model: ChildFluencyNet, stage: int) -> torch.optim.Optimizer:
    """
    WavLM transformer layers get very small LR to avoid forgetting.
    Classification heads get normal LR to learn task-specific features.

    Stage 1 (learning from scratch on SEP-28k):
        WavLM layers     : 1e-5
        Everything else  : 1e-4

    Stage 2 (fine-tuning pretrained model on UCLASS):
        WavLM layers     : 2e-6  ← even smaller, don't destroy Stage 1 learning
        Everything else  : 5e-5
    """
    if stage == 1:
        lr_wavlm = params['train']['lr_wavlm_stage1']   # 1e-5
        lr_other = params['train']['lr_heads_stage1']   # 1e-4
    else:
        lr_wavlm = params['train']['lr_wavlm_stage2']   # 2e-6
        lr_other = params['train']['lr_heads_stage2']   # 5e-5

    return torch.optim.AdamW([
        {'params': model.acoustic_encoder.wavlm.parameters(),
         'lr': lr_wavlm},
        {'params': model.acoustic_encoder.projection.parameters(),
         'lr': lr_other},
        {'params': model.lpe_module.parameters(),
         'lr': lr_other},
        {'params': model.shared_mlp.parameters(),
         'lr': lr_other},
        {'params': model.sld_head.parameters(),
         'lr': lr_other},
        {'params': model.od_head.parameters(),
         'lr': lr_other},
    ], weight_decay=0.01)


# ── Validation ─────────────────────────────────────────────────────────────
def evaluate(model, loader, device) -> float:
    """Returns F1 score on validation set using SLD head predictions."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            audio  = batch['audio'].to(device)
            lpe    = batch['lpe_features'].to(device)
            labels = batch['binary_label'].cpu().numpy().astype(int)

            out   = model(audio, lpe)
            probs = torch.sigmoid(out['sld_logit']).cpu().numpy()
            preds = (probs > 0.5).astype(int)

            all_preds.extend(preds)
            all_labels.extend(labels)

    return f1_score(all_labels, all_preds, zero_division=0)


# ── Checkpoint Saving ──────────────────────────────────────────────────────
def save_checkpoint(
    model, optimizer, epoch, val_f1, stage, is_best=False
):
    state = {
        'epoch'     : epoch,
        'stage'     : stage,
        'val_f1'    : val_f1,
        'model'     : model.state_dict(),
        'optimizer' : optimizer.state_dict(),
    }

    # Save every epoch — essential for Kaggle 12-hour resuming
    epoch_path = OUTPUT_DIR / f'stage{stage}_epoch_{epoch:02d}.pt'
    torch.save(state, epoch_path)
    print(f"  Saved epoch checkpoint → {epoch_path.name}")

    if is_best:
        best_path = OUTPUT_DIR / f'stage{stage}_best.pt'
        torch.save(state, best_path)
        print(f"  ★ New best! Saved → {best_path.name}")


# ── Stage 1 Training ───────────────────────────────────────────────────────
def train_stage1(args, device):
    print("\n" + "="*60)
    print("  STAGE 1 — Pretraining on SEP-28k")
    print("="*60)

    batch_size = params['train']['batch_size_stage1']
    epochs     = params['train']['epochs_stage1']

    # ── Dataset ──
    if ON_KAGGLE:
        manifest = DATA_DIR / 'data/interim/stage1_train.csv'
    else:
        manifest = DATA_DIR / 'interim/stage1_train.csv'

    df       = pd.read_csv(manifest)
    df       = fix_paths(df)
    df.to_csv('/tmp/stage1_fixed.csv', index=False)

    full_ds  = SEP28kDataset('/tmp/stage1_fixed.csv' if ON_KAGGLE else manifest)
    val_n    = int(0.15 * len(full_ds))
    train_n  = len(full_ds) - val_n
    train_ds, val_ds = random_split(
        full_ds, [train_n, val_n],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=NUM_WORKERS
    )
    print(f"Train: {train_n:,} | Val: {val_n:,} | Batch: {batch_size}")

    # ── Model ──
    model = ChildFluencyNet(
        wavlm_name   = params['model'].get('wavlm_name', 'microsoft/wavlm-large'),
        acoustic_dim = params['model']['acoustic_dim'],
        lpe_dim      = params['model']['lpe_dim'],
        hidden_dim   = params['model']['hidden_dim'],
        dropout      = params['model']['dropout']
    ).to(device)

    optimizer = build_optimizer(model, stage=1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    # Weighted loss — SLD is minority class
    sld_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([params['train']['pos_weight_sld']]).to(device)
    )
    od_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([params['train']['pos_weight_od']]).to(device)
    )

    # ── Resume if checkpoint provided ──
    start_epoch = 1
    best_f1     = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_f1     = ckpt['val_f1']
        print(f"Resumed from epoch {ckpt['epoch']} | Best F1: {best_f1:.4f}")

    # ── Training Loop ──
    mlflow.set_experiment("childfluency-stage1")

    with mlflow.start_run():
        mlflow.log_params({
            'stage': 1,
            'epochs': epochs,
            'batch_size': batch_size
        })

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            losses = []

            pbar = tqdm(train_loader,
                        desc=f"S1 Epoch {epoch}/{epochs}")

            for batch in pbar:
                audio    = batch['audio'].to(device)
                lpe      = batch['lpe_features'].to(device)
                sld_y    = batch['sld_label'].to(device)
                od_y     = batch['od_label'].to(device)

                optimizer.zero_grad()
                out  = model(audio, lpe)

                # Multi-task loss: SLD is primary, OD is auxiliary
                loss = sld_loss_fn(out['sld_logit'], sld_y) + \
                       0.5 * od_loss_fn(out['od_logit'], od_y)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                losses.append(loss.item())
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            scheduler.step()

            avg_loss = float(np.mean(losses))
            val_f1   = evaluate(model, val_loader, device)
            is_best  = val_f1 > best_f1

            if is_best:
                best_f1 = val_f1

            mlflow.log_metrics(
                {'train_loss': avg_loss, 'val_f1': val_f1},
                step=epoch
            )

            print(f"\nEpoch {epoch}/{epochs} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Val F1: {val_f1:.4f} | "
                  f"Best F1: {best_f1:.4f}")

            save_checkpoint(model, optimizer, epoch, val_f1, stage=1,
                            is_best=is_best)

    print(f"\nStage 1 complete. Best Val F1: {best_f1:.4f}")
    print(f"Best model → {OUTPUT_DIR}/stage1_best.pt")


# ── Stage 2 Training ───────────────────────────────────────────────────────
def train_stage2(args, device):
    print("\n" + "="*60)
    print("  STAGE 2 — Pediatric Fine-tuning on UCLASS")
    print("="*60)

    batch_size = params['train']['batch_size_stage2']
    epochs     = params['train']['epochs_stage2']

    # ── Check stage2_train.csv exists ──
    if ON_KAGGLE:
        manifest = DATA_DIR / 'data/interim/stage2_train.csv'
        lpe_dir  = str(DATA_DIR / 'data/processed/lpe_features')
    else:
        manifest = DATA_DIR / 'interim/stage2_train.csv'
        lpe_dir  = str(DATA_DIR / 'processed/lpe_features')

    if not Path(manifest).exists():
        print(f"ERROR: {manifest} not found.")
        print("Run make_stage2.py first to create Stage 2 manifest.")
        return

    df  = pd.read_csv(manifest)
    df  = fix_paths(df)
    df.to_csv('/tmp/stage2_fixed.csv', index=False)

    full_ds = UCLASSDataset(
        manifest_csv = '/tmp/stage2_fixed.csv' if ON_KAGGLE else str(manifest),
        lpe_dir      = lpe_dir
    )

    val_n   = int(0.15 * len(full_ds))
    train_n = len(full_ds) - val_n
    train_ds, val_ds = random_split(
        full_ds, [train_n, val_n],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=NUM_WORKERS
    )
    print(f"Train: {train_n:,} | Val: {val_n:,} | Batch: {batch_size}")

    # ── Model — load Stage 1 weights ──
    stage1_ckpt = OUTPUT_DIR / 'stage1_best.pt'

    if ON_KAGGLE:
        # On Kaggle, Stage 1 checkpoint uploaded as separate dataset
        stage1_ckpt = Path('/kaggle/input/childfluency-stage1/stage1_best.pt')

    model = ChildFluencyNet(
        wavlm_name   = params['model'].get('wavlm_name', 'microsoft/wavlm-large'),
        acoustic_dim = params['model']['acoustic_dim'],
        lpe_dim      = params['model']['lpe_dim'],
        hidden_dim   = params['model']['hidden_dim'],
        dropout      = params['model']['dropout']
    ).to(device)

    if stage1_ckpt.exists():
        ckpt = torch.load(stage1_ckpt, map_location=device)
        model.load_state_dict(ckpt['model'])
        print(f"Loaded Stage 1 weights from {stage1_ckpt}")
    else:
        print(f"WARNING: Stage 1 checkpoint not found at {stage1_ckpt}")
        print("Training Stage 2 from scratch (not recommended)")

    optimizer = build_optimizer(model, stage=2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    # Binary loss for UCLASS (no segment-level SLD/OD labels)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([params['train']['pos_weight_sld']]).to(device)
    )

    start_epoch = 1
    best_f1     = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_f1     = ckpt['val_f1']
        print(f"Resumed from epoch {ckpt['epoch']} | Best F1: {best_f1:.4f}")

    mlflow.set_experiment("childfluency-stage2")

    with mlflow.start_run():
        mlflow.log_params({
            'stage': 2,
            'epochs': epochs,
            'batch_size': batch_size
        })

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            losses = []

            pbar = tqdm(train_loader,
                        desc=f"S2 Epoch {epoch}/{epochs}")

            for batch in pbar:
                audio  = batch['audio'].to(device)
                lpe    = batch['lpe_features'].to(device)
                labels = batch['binary_label'].to(device)

                optimizer.zero_grad()
                out  = model(audio, lpe)

                # Binary loss using SLD head
                loss = criterion(out['sld_logit'], labels)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                losses.append(loss.item())
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            scheduler.step()

            avg_loss = float(np.mean(losses))
            val_f1   = evaluate(model, val_loader, device)
            is_best  = val_f1 > best_f1

            if is_best:
                best_f1 = val_f1

            mlflow.log_metrics(
                {'train_loss': avg_loss, 'val_f1': val_f1},
                step=epoch
            )

            print(f"\nEpoch {epoch}/{epochs} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Val F1: {val_f1:.4f} | "
                  f"Best F1: {best_f1:.4f}")

            save_checkpoint(model, optimizer, epoch, val_f1, stage=2,
                            is_best=is_best)

    print(f"\nStage 2 complete. Best Val F1: {best_f1:.4f}")
    print(f"Best model → {OUTPUT_DIR}/stage2_best.pt")


# ── Entry Point ────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='Train ChildFluency-Net')
    parser.add_argument(
        '--stage', type=int, choices=[1, 2], required=True,
        help='Training stage: 1 = pretrain on SEP-28k, 2 = fine-tune on UCLASS'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume from (optional)'
    )
    return parser.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Device    : {device}")
    print(f"Stage     : {args.stage}")
    print(f"On Kaggle : {ON_KAGGLE}")
    if args.resume:
        print(f"Resuming  : {args.resume}")

    if args.stage == 1:
        train_stage1(args, device)
    else:
        train_stage2(args, device)