"""
Positive controls + a symmetric Tier 4, on the popularity-matched test
=====================================================================
Same pairs and 5 folds as evaluate_gnn_kfold_matched.py. Answers two questions:

  1. Is the matched test too strict to show any signal?  Positive controls from the literature:
       PC1  Vilar-style (Vilar et al. 2012): max Tanimoto between one drug and the other drug's
            documented partners in the TRAINING fold, taken in both directions
       PC2  shared targets: Jaccard overlap of the two drugs' target sets (no labels)
       PC3  target-neighbour: max target-Jaccard between one drug and the other's training partners
  2. Does Tier 4 improve with an order-free pair encoder and longer training?
       Classifier input [z_a + z_b ; z_a ⊙ z_b] instead of [z_a ; z_b] (so f(a, b) = f(b, a)),
       trained for 30 and 100 epochs.

Also: Tier 2/3 AUROC restricted to pairs where both drugs have a footprint.

Usage:  python -m src.evaluation.tier4_fix_and_controls
Writes: outputs/tier4_fix_and_controls.json
"""

import json, os, sys
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.evaluation.evaluate_gnn_kfold_matched import build_matched_pairs  # installs HeteroData stand-in
from src.evaluation.analyze_tier4_attention import score
from src.config import settings
from src.data.pyg_dataset import build_hetero_data, load_pkl
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_all_drugs
from src.evaluation.evaluate_gnn_kfold import K_FOLDS, HIDDEN, LR, SEED, DEVICE, BATCH_SIZE, extract_batch
from src.evaluation.metrics import calculate_ddi_metrics
import src.evaluation.evaluate_gnn_kfold as kfold


class SymmetricHAN(DrugSafetyHAN):
    """DrugSafetyHAN with an order-free pair encoder: [z_a + z_b ; z_a ⊙ z_b]."""

    def forward(self, xgi, xpi, xgj, xpj):
        def embed(xg, xp):
            h_g, h_p = self.feature_encoder(xg, xp)
            logits = torch.cat([(h_g * self.meta_attention[0]).sum(1, keepdim=True),
                                (h_p * self.meta_attention[1]).sum(1, keepdim=True)], dim=1)
            w = torch.softmax(logits, dim=1)
            return w[:, :1] * h_g + w[:, 1:] * h_p
        zi, zj = embed(xgi, xpi), embed(xgj, xpj)
        return self.classifier(torch.cat([zi + zj, zi * zj], dim=1)).squeeze()


def tanimoto_matrix(fp):
    x = fp.astype(np.float32)
    inter = x @ x.T
    cnt = x.sum(1)
    union = cnt[:, None] + cnt[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def neighbour_score(sim, idx, pairs, train_partners):
    """max similarity between one drug and the other's training partners, both directions."""
    out = np.zeros(len(pairs))
    for k, (a, b) in enumerate(pairs):
        best = 0.0
        for x, y in ((a, b), (b, a)):
            ps = [idx[p] for p in train_partners.get(x, ()) if p != y and p in idx]
            if ps and y in idx:
                best = max(best, float(sim[idx[y], ps].max()))
        out[k] = best
    return out


def run():
    torch.manual_seed(SEED); np.random.seed(SEED)
    db = create_engine(settings.DB_URL)
    drug_ids = load_all_drugs(db)['id'].values
    idx = {d: i for i, d in enumerate(drug_ids)}
    pairs, labels, _, _ = build_matched_pairs(db)

    # similarity matrices over all drugs
    fp = load_pkl(settings.CHEMICAL_FEATURES).reindex(drug_ids).fillna(0).values
    tan = tanimoto_matrix(fp)
    dt = pd.read_sql("SELECT drug_id, target_uniprot_id FROM drug_targets WHERE target_uniprot_id IS NOT NULL", db)
    targets = dt.groupby('drug_id')['target_uniprot_id'].apply(set).to_dict()
    prot = {p: j for j, p in enumerate(sorted(set(dt['target_uniprot_id'])))}
    T = np.zeros((len(drug_ids), len(prot)), dtype=np.float32)
    for d, ts in targets.items():
        if d in idx:
            T[idx[d], [prot[t] for t in ts]] = 1
    tjac = tanimoto_matrix(T)   # Jaccard on binary target sets

    gen, phe = load_pkl(settings.HIN_GENOMIC_FEATURES), load_pkl(settings.HIN_PHENOTYPIC_FEATURES)

    def cos_dict(vec):
        s, both = np.zeros(len(pairs)), np.zeros(len(pairs), bool)
        for k, (a, b) in enumerate(pairs):
            if a in vec and b in vec:
                u, v = vec[a], vec[b]; n = np.linalg.norm(u) * np.linalg.norm(v)
                s[k] = u @ v / n if n else 0; both[k] = True
        return s, both
    g_s, g_both = cos_dict(gen)
    p_s, p_both = cos_dict(phe)

    data = build_hetero_data()
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    rows = defaultdict(list)
    for fold, (tr, te) in enumerate(skf.split(pairs, labels), 1):
        print(f'── Fold {fold}/{K_FOLDS}', flush=True)
        y = labels[te]
        partners = defaultdict(set)
        for (a, b), l in zip(pairs[tr], labels[tr]):
            if l == 1:
                partners[a].add(b); partners[b].add(a)
        pc = {'PC1 Vilar-style (chemical neighbours)': neighbour_score(tan, idx, pairs[te], partners),
              'PC2 shared targets (Jaccard)': np.array([tjac[idx[a], idx[b]] for a, b in pairs[te]]),
              'PC3 target neighbours': neighbour_score(tjac, idx, pairs[te], partners)}
        for k, v in pc.items():
            rows[k].append(roc_auc_score(y, v))
        for k, s, both in [('Tier 3 protein route, both have footprints', g_s, g_both),
                           ('Tier 3 side-effect route, both have footprints', p_s, p_both)]:
            m = both[te]
            rows[k].append(roc_auc_score(y[m], s[te][m]) if len(set(y[m])) == 2 else np.nan)
            rows[k + ' (share of pairs)'].append(float(m.mean()))

        for epochs in (30, 100):
            kfold.EPOCHS = epochs
            torch.manual_seed(SEED + fold)
            model = SymmetricHAN(genomic_dim=data.genomic_dims, pheno_dim=data.pheno_dims, hidden_dim=HIDDEN).to(DEVICE)
            model.classifier[0] = nn.Linear(2 * HIDDEN, HIDDEN).to(DEVICE)
            opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
            kfold.train_one_fold(model, opt, nn.BCEWithLogitsLoss(), pairs[tr], labels[tr], data, idx, DEVICE)
            p = score(model, pairs[te], data, idx)
            m = calculate_ddi_metrics(y, p)
            for k in ('AUROC', 'AUPR', 'EF@1%'):
                rows[f'Tier 4 symmetric, {epochs} epochs · {k}'].append(m[k])
        print('   ' + '  '.join(f'{k}={v[-1]:.4f}' for k, v in rows.items()), flush=True)

    report = {k: [round(float(np.nanmean(v)), 4), round(float(np.nanstd(v)), 4)] for k, v in rows.items()}
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tier4_fix_and_controls.json')
    json.dump(report, open(out, 'w', encoding='utf-8'), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
