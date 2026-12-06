"""
Tier 4 analyses A1 + A2: popularity-shortcut checks on the learned attention
============================================================
Re-runs the exact 5-fold protocol of evaluate_gnn_kfold.py (same pairs, negatives, folds, seeds,
training loop) and, for every fold's trained model, records:

  A1  the per-drug attention weights α_protein / α_side-effect that the model really uses
      (han_classifier.embed_drug), grouped by what data the drug has:
        side-effect input: real SIDER record · ATC-cohort average · none (learned null)
        protein input:     footprint present · absent (all-zero row)
  A2  pair-order symmetry: every test pair scored as f(a, b) and f(b, a).

The model logs in train.py (softmax of the mean query vector) are not per-drug α; this is.

Usage:  python -m src.evaluation.analyze_tier4_attention
Writes: outputs/tier4_attention_symmetry.json
"""

import json, os, sys, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# pyg_dataset only uses HeteroData as a container; stand in for it when torch_geometric is absent
try:
    import torch_geometric.data  # noqa: F401
except ImportError:
    class _Store(dict):
        __getattr__ = dict.__getitem__
        def __setattr__(self, k, v): self[k] = v

    class HeteroData:
        def __init__(self): self.__dict__['_stores'] = {}
        def __getitem__(self, k): return self._stores.setdefault(k, _Store())

    pyg = types.ModuleType('torch_geometric'); pyg.data = types.ModuleType('torch_geometric.data')
    pyg.data.HeteroData = HeteroData
    sys.modules['torch_geometric'] = pyg; sys.modules['torch_geometric.data'] = pyg.data

from src.config import settings
from src.data.pyg_dataset import build_hetero_data, load_pkl
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_all_drugs
from src.evaluation.evaluate_gnn_kfold import (K_FOLDS, HIDDEN, LR, SEED, DEVICE, BATCH_SIZE,
                                               build_dataset, train_one_fold, extract_batch)
from src.evaluation.metrics import calculate_ddi_metrics


def drug_attention(model, xg, xp):
    """α for every drug, computed exactly as DrugSafetyHAN.embed_drug does."""
    model.eval()
    with torch.no_grad():
        h_g, h_p = model.feature_encoder(xg.to(DEVICE), xp.to(DEVICE))
        logit_g = torch.sum(h_g * model.meta_attention[0], dim=1, keepdim=True)
        logit_p = torch.sum(h_p * model.meta_attention[1], dim=1, keepdim=True)
        return F.softmax(torch.cat([logit_g, logit_p], dim=1), dim=1)[:, 0].cpu().numpy()


def score(model, pairs, data, drug_to_idx, swap=False):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start:start + BATCH_SIZE]
            if swap:
                batch = batch[:, ::-1]
            p = torch.sigmoid(model(*extract_batch(batch, data, drug_to_idx, DEVICE)))
            out.append(p.reshape(-1))
    return torch.cat(out).cpu().numpy()


def run():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = build_hetero_data()
    db_engine = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_ids = all_drugs_df['id'].values
    drug_to_idx = {did: i for i, did in enumerate(drug_ids)}
    pairs, labels = build_dataset(db_engine, all_drugs_df)

    # data groups per drug
    real_pheno = set(load_pkl(settings.HIN_PHENOTYPIC_FEATURES))
    xg, xp = data['drug'].x_genomic, data['drug'].x_pheno
    has_pheno = (xp.abs().sum(1) > 0).numpy()
    has_gen = (xg.abs().sum(1) > 0).numpy()
    pheno_group = np.where([d in real_pheno for d in drug_ids], 'real record',
                           np.where(has_pheno, 'ATC average', 'learned null'))
    gen_group = np.where(has_gen, 'protein footprint', 'no protein footprint')

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    alphas, fold_metrics, sym = [], [], []
    for fold, (tr, te) in enumerate(skf.split(pairs, labels), 1):
        print(f'── Fold {fold}/{K_FOLDS}')
        torch.manual_seed(SEED + fold)
        model = DrugSafetyHAN(genomic_dim=data.genomic_dims, pheno_dim=data.pheno_dims,
                              hidden_dim=HIDDEN).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        train_one_fold(model, optimizer, nn.BCEWithLogitsLoss(), pairs[tr], labels[tr],
                       data, drug_to_idx, DEVICE)

        alphas.append(drug_attention(model, xg, xp))

        p_ab = score(model, pairs[te], data, drug_to_idx)
        p_ba = score(model, pairs[te], data, drug_to_idx, swap=True)
        m = calculate_ddi_metrics(labels[te], p_ab)
        fold_metrics.append(m)
        sym.append({
            'mean_abs_diff': float(np.mean(np.abs(p_ab - p_ba))),
            'median_abs_diff': float(np.median(np.abs(p_ab - p_ba))),
            'share_flip_at_0.5': float(np.mean((p_ab > .5) != (p_ba > .5))),
            'auroc_ab': float(roc_auc_score(labels[te], p_ab)),
            'auroc_ba': float(roc_auc_score(labels[te], p_ba)),
            'auroc_avg': float(roc_auc_score(labels[te], (p_ab + p_ba) / 2)),
        })
        print(f"   AUROC {m['AUROC']:.4f}  |p(a,b) − p(b,a)| mean {sym[-1]['mean_abs_diff']:.4f}")

    a = np.stack(alphas)                 # folds × drugs, α_protein
    a_mean = a.mean(0)

    def summary(mask):
        per_fold = a[:, mask].mean(1)
        return {'drugs': int(mask.sum()),
                'alpha_protein_mean': float(a_mean[mask].mean()),
                'alpha_protein_fold_sd': float(per_fold.std()),
                'alpha_protein_q10_q90': [float(np.quantile(a_mean[mask], .1)),
                                          float(np.quantile(a_mean[mask], .9))]}

    report = {
        'protocol': 'evaluate_gnn_kfold.py re-run on ' + str(DEVICE),
        'kfold_metrics_mean': {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0]},
        'kfold_metrics_sd': {k: float(np.std([f[k] for f in fold_metrics])) for k in fold_metrics[0]},
        'A1_by_side_effect_group': {g: summary(pheno_group == g)
                                   for g in ['real record', 'ATC average', 'learned null']},
        'A1_by_protein_group': {g: summary(gen_group == g)
                                for g in ['protein footprint', 'no protein footprint']},
        'A1_cross': {f'{gg} / {pg}': summary((gen_group == gg) & (pheno_group == pg))
                     for gg in ['protein footprint', 'no protein footprint']
                     for pg in ['real record', 'ATC average', 'learned null']},
        'A2_per_fold': sym,
        'A2_mean': {k: float(np.mean([s[k] for s in sym])) for k in sym[0]},
    }
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tier4_attention_symmetry.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
