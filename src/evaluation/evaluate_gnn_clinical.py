"""
Stage 5 — Action 2: Asymmetric Clinical Evaluation
===================================================
The model is TRAINED at 1:1 (positive : negative) to maintain healthy
backpropagation gradients, then EVALUATED at 1:10 and 1:100 imbalance
— reflecting the actual clinical drug-safety screening universe where
dangerous interactions are a rare minority.

This script reports: AUROC, AUPR, EF@1%, and Precision@K.
"""

import os, sys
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

# ── Hyper-parameters ────────────────────────────────────────────────────────
EPOCHS      = 30       # ← raise to 300-1000 on a GPU
BATCH_SIZE  = 128
HIDDEN      = 64
LR          = 1e-3
SEED        = 42
EF_FRAC     = 0.01
# Imbalance ratios to evaluate at inference
EVAL_RATIOS = [1, 10, 100]
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ─────────────────────────────────────────────────────────────────────────────


def extract_batch(batch_pairs, data, drug_to_idx, device):
    idx_i = [drug_to_idx.get(r[0], 0) for r in batch_pairs]
    idx_j = [drug_to_idx.get(r[1], 0) for r in batch_pairs]
    return (
        data['drug'].x_genomic[idx_i].to(device),
        data['drug'].x_pheno[idx_i].to(device),
        data['drug'].x_genomic[idx_j].to(device),
        data['drug'].x_pheno[idx_j].to(device),
    )


def score_pairs(model, pairs, data, drug_to_idx, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for start in range(0, len(pairs), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(pairs))
            xgi, xpi, xgj, xpj = extract_batch(pairs[start:end], data, drug_to_idx, device)
            logits = model(xgi, xpi, xgj, xpj)
            p = torch.sigmoid(logits)
            all_preds.append(p.unsqueeze(0) if p.dim() == 0 else p)
    return torch.cat(all_preds).cpu().numpy()


def run_clinical_eval():
    # Reproducibility: seed both numpy and torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print(f"⚕️  STAGE 5 — ASYMMETRIC CLINICAL EVALUATION  [{DEVICE}]")
    print("=" * 60)

    data         = build_hetero_data()
    db_engine    = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_to_idx  = {did: i for i, did in enumerate(all_drugs_df['id'].values)}

    positive_df = load_positive_pairs(db_engine)

    # ── Split positives FIRST — prevents test pairs appearing in train_df ─
    pos_train, pos_test = train_test_split(
        positive_df, test_size=0.2, random_state=SEED)
    n_pos_train = len(pos_train)

    # ── Phase 1: Train on 1:1 balanced set (pos_train only) ──────────────
    print(f"\n📚 Building balanced 1:1 training corpus ({n_pos_train} pos + {n_pos_train} neg)...")
    neg_train = sample_negative_pairs(pos_train, all_drugs_df, seed=SEED)
    neg_train = neg_train.sample(n=n_pos_train, random_state=SEED)
    train_df  = pd.concat([pos_train, neg_train], ignore_index=True).sample(
        frac=1, random_state=SEED).reset_index(drop=True)

    train_pairs  = train_df[['id1', 'id2']].values
    train_labels = train_df['label'].values.astype(np.float32)

    model     = DrugSafetyHAN(data.genomic_dims, data.pheno_dims, HIDDEN).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    # BCEWithLogitsLoss: numerically stable, model returns raw logits
    criterion = nn.BCEWithLogitsLoss()

    print(f"🧠 Training for {EPOCHS} epochs on device={DEVICE} ...")
    model.train()
    for epoch in range(EPOCHS):
        perm         = np.random.permutation(len(train_pairs))
        train_pairs  = train_pairs[perm]
        train_labels = train_labels[perm]
        for start in range(0, len(train_pairs), BATCH_SIZE):
            end  = min(start + BATCH_SIZE, len(train_pairs))
            xgi, xpi, xgj, xpj = extract_batch(train_pairs[start:end], data, drug_to_idx, DEVICE)
            y    = torch.tensor(train_labels[start:end], dtype=torch.float32).to(DEVICE)
            optimizer.zero_grad()
            logits = model(xgi, xpi, xgj, xpj)
            criterion(logits, y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}")

    # ── Phase 2: Evaluate at multiple imbalance ratios ───────────────────
    print(f"\n🔬 Evaluating at clinical imbalance ratios (held-out {len(pos_test)} positives)...")
    print("\n" + "=" * 60)
    print(f"  {'Ratio':12s}  {'AUROC':>6}  {'AUPR':>6}  {'EF@1%':>6}")
    print("=" * 60)

    for ratio in EVAL_RATIOS:
        n_neg = len(pos_test) * ratio
        neg_eval = sample_negative_pairs(pos_test, all_drugs_df, seed=SEED + ratio)
        replace_flag = n_neg > len(neg_eval)
        neg_eval = neg_eval.sample(n=n_neg, replace=replace_flag, random_state=SEED + ratio)
        eval_df  = pd.concat([pos_test, neg_eval], ignore_index=True).reset_index(drop=True)

        y_scores = score_pairs(model, eval_df[['id1', 'id2']].values, data, drug_to_idx, DEVICE)
        y_true   = eval_df['label'].values.astype(np.float32)
        m        = calculate_ddi_metrics(y_true, y_scores, ef_fraction=EF_FRAC)

        print(f"  1:{ratio:<10}  {m['AUROC']:>6.4f}  {m['AUPR']:>6.4f}  {m['EF@1%']:>6.2f}")

    print("=" * 60)
    print("\n✅ Clinical evaluation complete.")


if __name__ == '__main__':
    run_clinical_eval()
