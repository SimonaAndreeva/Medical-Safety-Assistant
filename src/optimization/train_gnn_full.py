"""
Stage 5 — Action 1: Full Convergence Training (GPU-aware)
==========================================================
Identical to train_gnn.py but with:
  • Automatic CUDA detection — no code changes needed for cloud/laptop
  • 500 epochs by default (configurable via --epochs flag)
  • AUROC is measured on the validation set every 25 epochs
  • Best-AUROC checkpoint is saved to data/checkpoints/han_best.pt
  • Final predictions are exported to data/predictions/han_predictions.csv

Usage:
    python src/optimization/train_gnn_full.py              # CPU/GPU auto
    python src/optimization/train_gnn_full.py --epochs 100 # quick test
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings
from src.data.pyg_dataset import build_hetero_data
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, sample_negative_pairs
from src.evaluation.metrics import calculate_ddi_metrics

# ── Defaults (overridable via CLI) ───────────────────────────────────────────
DEFAULT_EPOCHS     = 500
BATCH_SIZE         = 256   # larger batches saturate GPU VRAM efficiently
HIDDEN             = 64
LR                 = 1e-3
EF_FRAC            = 0.01
CHECKPOINT_DIR     = "data/checkpoints"
PREDICTIONS_DIR    = "data/predictions"
SEED               = 42
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Full-convergence HAN training")
    p.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    p.add_argument('--batch',  type=int, default=BATCH_SIZE)
    p.add_argument('--hidden', type=int, default=HIDDEN)
    p.add_argument('--lr',     type=float, default=LR)
    return p.parse_args()


def extract_batch(batch_pairs, data, drug_to_idx, device):
    idx_i = [drug_to_idx.get(r[0], 0) for r in batch_pairs]
    idx_j = [drug_to_idx.get(r[1], 0) for r in batch_pairs]
    return (
        data['drug'].x_genomic[idx_i].to(device),
        data['drug'].x_pheno[idx_i].to(device),
        data['drug'].x_genomic[idx_j].to(device),
        data['drug'].x_pheno[idx_j].to(device),
    )


def score_pairs(model, pairs, data, drug_to_idx, device, batch_size):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            xgi, xpi, xgj, xpj = extract_batch(pairs[start:end], data, drug_to_idx, device)
            logits = model(xgi, xpi, xgj, xpj)
            # Convert logits to probabilities for metric computation
            p = torch.sigmoid(logits)
            all_preds.append(p.unsqueeze(0) if p.dim() == 0 else p)
    return torch.cat(all_preds).cpu().numpy()


def main():
    args   = parse_args()
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print(f"🚀 STAGE 5 — FULL CONVERGENCE TRAINING")
    print(f"   Device : {DEVICE}")
    print(f"   Epochs : {args.epochs}")
    print(f"   Batch  : {args.batch}")
    print(f"   Hidden : {args.hidden}")
    print("=" * 60)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)

    data         = build_hetero_data()
    db_engine    = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_to_idx  = {did: i for i, did in enumerate(all_drugs_df['id'].values)}

    positive_df = load_positive_pairs(db_engine)
    negative_df = sample_negative_pairs(positive_df, all_drugs_df, seed=SEED)
    negative_df = negative_df.sample(n=len(positive_df), random_state=SEED)
    full_df     = pd.concat([positive_df, negative_df], ignore_index=True).sample(
        frac=1, random_state=SEED).reset_index(drop=True)

    pairs  = full_df[['id1', 'id2']].values
    labels = full_df['label'].values.astype(np.float32)

    train_pairs, val_pairs, train_labels, val_labels = train_test_split(
        pairs, labels, test_size=0.2, random_state=SEED, stratify=labels)

    print(f"\n📊 Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    torch.manual_seed(SEED)

    model     = DrugSafetyHAN(data.genomic_dims, data.pheno_dims, args.hidden).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # BCEWithLogitsLoss: numerically stable, expects raw logits
    criterion = nn.BCEWithLogitsLoss()

    best_auroc    = 0.0
    history       = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm         = np.random.permutation(len(train_pairs))
        train_pairs  = train_pairs[perm]
        train_labels = train_labels[perm]
        epoch_loss   = 0.0

        for start in range(0, len(train_pairs), args.batch):
            end    = min(start + args.batch, len(train_pairs))
            xgi, xpi, xgj, xpj = extract_batch(train_pairs[start:end], data, drug_to_idx, DEVICE)
            y      = torch.tensor(train_labels[start:end], dtype=torch.float32).to(DEVICE)
            optimizer.zero_grad()
            logits = model(xgi, xpi, xgj, xpj)
            criterion(logits, y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += logits.detach().cpu().numpy().mean()

        scheduler.step()

        # ── Validation checkpoint every 25 epochs ─────────────────────────
        if epoch % 25 == 0 or epoch == args.epochs:
            scores = score_pairs(model, val_pairs, data, drug_to_idx, DEVICE, args.batch)
            m      = calculate_ddi_metrics(val_labels, scores, ef_fraction=EF_FRAC)
            auroc  = m['AUROC']
            history.append({'epoch': epoch, **m})
            tag = ""
            if auroc > best_auroc:
                best_auroc = auroc
                torch.save(model.state_dict(),
                           os.path.join(CHECKPOINT_DIR, 'han_best.pt'))
                tag = "  ⭐ NEW BEST"
            print(f"Epoch {epoch:>4}/{args.epochs}  "
                  f"AUROC={auroc:.4f}  AUPR={m['AUPR']:.4f}  "
                  f"EF@1%={m['EF@1%']:.2f}{tag}")

    # ── Export final predictions ───────────────────────────────────────────
    print(f"\n💾 Best val AUROC: {best_auroc:.4f}")
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, 'han_best.pt')))
    all_scores = score_pairs(model, val_pairs, data, drug_to_idx, DEVICE, args.batch)

    out_df = pd.DataFrame({
        'id1':           val_pairs[:, 0],
        'id2':           val_pairs[:, 1],
        'true_label':    val_labels,
        'predicted_prob': all_scores,
    })
    out_path = os.path.join(PREDICTIONS_DIR, 'han_predictions.csv')
    out_df.to_csv(out_path, index=False)
    print(f"📄 Predictions saved → {out_path}")

    # ── History log ───────────────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(CHECKPOINT_DIR, 'training_history.csv'), index=False)
    print(f"📈 Training history → {CHECKPOINT_DIR}/training_history.csv")
    print("\n✅ Full convergence training complete.")


if __name__ == '__main__':
    main()
