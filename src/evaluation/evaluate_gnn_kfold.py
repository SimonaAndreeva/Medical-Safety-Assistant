"""
Stage 5 — Action 3: 5-Fold Stratified Cross-Validation for the DrugSafetyHAN
==============================================================================
Trains a fresh HAN model for each of the K=5 folds and aggregates the final
AUROC / AUPR / EF@1% across all held-out slices, guaranteeing that the
reported performance is generalized across the entire DrugCentral universe.
"""

import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings
from src.data.pyg_dataset import build_hetero_data
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, sample_negative_pairs
from src.evaluation.metrics import calculate_ddi_metrics

# ── Hyper-parameters ────────────────────────────────────────────────────────
K_FOLDS   = 5
EPOCHS    = 30        # ← raise to 300-1000 on a GPU
BATCH_SIZE = 128
HIDDEN    = 64
LR        = 1e-3
SEED      = 42
EF_FRAC   = 0.01
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ─────────────────────────────────────────────────────────────────────────────


def build_dataset(db_engine, all_drugs_df):
    """Returns (pairs np.ndarray, labels np.ndarray) at 1:1 balance."""
    positive_df = load_positive_pairs(db_engine)
    negative_df  = sample_negative_pairs(positive_df, all_drugs_df, seed=SEED)
    negative_df  = negative_df.sample(n=len(positive_df), random_state=SEED)
    combined     = pd.concat([positive_df, negative_df], ignore_index=True).sample(
        frac=1, random_state=SEED
    ).reset_index(drop=True)
    pairs  = combined[['id1', 'id2']].values
    labels = combined['label'].values.astype(np.float32)
    return pairs, labels


def extract_batch(batch_pairs, data, drug_to_idx, device):
    idx_i = [drug_to_idx.get(r[0], 0) for r in batch_pairs]
    idx_j = [drug_to_idx.get(r[1], 0) for r in batch_pairs]
    return (
        data['drug'].x_genomic[idx_i].to(device),
        data['drug'].x_pheno[idx_i].to(device),
        data['drug'].x_genomic[idx_j].to(device),
        data['drug'].x_pheno[idx_j].to(device),
    )


def train_one_fold(model, optimizer, criterion, train_pairs, train_labels,
                   data, drug_to_idx, device):
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        perm = np.random.permutation(len(train_pairs))
        train_pairs  = train_pairs[perm]
        train_labels = train_labels[perm]

        for start in range(0, len(train_pairs), BATCH_SIZE):
            end    = min(start + BATCH_SIZE, len(train_pairs))
            xgi, xpi, xgj, xpj = extract_batch(train_pairs[start:end], data, drug_to_idx, device)
            y      = torch.tensor(train_labels[start:end], dtype=torch.float32).to(device)

            optimizer.zero_grad()
            logits = model(xgi, xpi, xgj, xpj)
            loss   = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            avg = epoch_loss / max(1, len(train_pairs) // BATCH_SIZE)
            print(f"    Epoch {epoch+1}/{EPOCHS}  loss={avg:.4f}")


def eval_fold(model, test_pairs, test_labels, data, drug_to_idx, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for start in range(0, len(test_pairs), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(test_pairs))
            xgi, xpi, xgj, xpj = extract_batch(test_pairs[start:end], data, drug_to_idx, device)
            logits = model(xgi, xpi, xgj, xpj)
            # sigmoid converts logits → probabilities before metric computation
            p = torch.sigmoid(logits)
            all_preds.append(p.unsqueeze(0) if p.dim() == 0 else p)
    preds = torch.cat(all_preds).cpu().numpy()
    return calculate_ddi_metrics(test_labels, preds, ef_fraction=EF_FRAC)


def run_kfold():
    # Global seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print(f"🔬 STAGE 5 — 5-Fold Stratified Cross-Validation  [{DEVICE}]")
    print("=" * 60)

    data       = build_hetero_data()
    db_engine  = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_to_idx  = {did: i for i, did in enumerate(all_drugs_df['id'].values)}

    pairs, labels = build_dataset(db_engine, all_drugs_df)

    skf     = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(pairs, labels), 1):
        print(f"\n── Fold {fold}/{K_FOLDS} ──────────────────────────────────────")
        train_pairs, test_pairs   = pairs[train_idx],  pairs[test_idx]
        train_labels, test_labels = labels[train_idx], labels[test_idx]

        # Fresh model for every fold — no weight leakage
        torch.manual_seed(SEED + fold)   # deterministic per fold
        model = DrugSafetyHAN(
            genomic_dim=data.genomic_dims,
            pheno_dim=data.pheno_dims,
            hidden_dim=HIDDEN
        ).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        # BCEWithLogitsLoss: numerically stable, expects raw logits
        criterion = nn.BCEWithLogitsLoss()

        train_one_fold(model, optimizer, criterion,
                       train_pairs, train_labels, data, drug_to_idx, DEVICE)

        metrics = eval_fold(model, test_pairs, test_labels, data, drug_to_idx, DEVICE)
        results.append(metrics)
        print(f"  ✅ Fold {fold}  AUROC={metrics['AUROC']:.4f}  "
              f"AUPR={metrics['AUPR']:.4f}  EF@1%={metrics['EF@1%']:.2f}")

    # ── Aggregate across all folds ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("🏆  CROSS-VALIDATED BENCHMARK (mean ± std)")
    print("=" * 60)
    for metric in ['AUROC', 'AUPR', 'EF@1%']:
        vals = [r[metric] for r in results]
        print(f"  {metric:8s}  {np.mean(vals):.4f} ± {np.std(vals):.4f}")


if __name__ == '__main__':
    run_kfold()
