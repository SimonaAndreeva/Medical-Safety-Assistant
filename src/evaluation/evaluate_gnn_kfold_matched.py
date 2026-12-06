"""
Tier 4 5-fold evaluation with popularity-matched negatives
==========================================================
evaluate_gnn_kfold.py samples each negative (a, c) by keeping the positive's first drug a and swapping
its partner b for a drug c matched on ATC class and target count. Only ~35% of those c ever appear in a
documented pair, so "does the second drug appear in documented pairs?" alone gives AUROC ≈ 0.92
(see analyze_tier4_attention.py, outputs/tier4_attention_symmetry.json).

Here each negative partner c is drawn from drugs that DO appear in documented pairs, with a number of
documented partners close to b's (same ATC level-2 class preferred), and every pair is put in random
order. Model, folds, seeds and training loop are unchanged (imported from evaluate_gnn_kfold.py).

Reported alongside the model:
  · leak baselines: AUROC of "how often does each drug appear in training positives" (no learning)
  · order test: AUROC with every test pair scored as f(b, a), and with both orders averaged
  · per-drug attention (A1) on the corrected model

Usage:  python -m src.evaluation.evaluate_gnn_kfold_matched
Writes: outputs/tier4_matched_negatives.json
"""

import json, os, sys
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.evaluation.analyze_tier4_attention import drug_attention, score  # also installs the HeteroData stand-in
from src.config import settings
from src.data.pyg_dataset import build_hetero_data, load_pkl
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs
from src.evaluation.evaluate_gnn_kfold import K_FOLDS, HIDDEN, LR, SEED, DEVICE, train_one_fold
from src.evaluation.metrics import calculate_ddi_metrics

TOLERANCE = 0.2   # partner-count match: |deg(c) − deg(b)| ≤ max(1, 20% of deg(b)), widened if empty


def matched_negatives(positive_df, db_engine, seed):
    rng = np.random.default_rng(seed)
    pos = positive_df[['id1', 'id2']].values
    deg = Counter(pos[:, 0]) + Counter(pos[:, 1])          # documented partners per drug
    known = set(map(tuple, pos)) | set(map(tuple, pos[:, ::-1]))
    df_atc = pd.read_sql("SELECT drug_id, atc_code FROM drug_atc_codes", db_engine)
    atc2 = df_atc.assign(p=df_atc['atc_code'].str[:3]).groupby('drug_id')['p'].apply(set).to_dict()

    pool = np.array(sorted(deg))                            # only drugs that appear in documented pairs
    pool_deg = np.array([deg[d] for d in pool])
    used, rows = set(), []
    for a, b in pos:
        for tol in (TOLERANCE, .5, 1.0, np.inf):
            near = pool[np.abs(pool_deg - deg[b]) <= max(1, tol * deg[b])]
            cands = [c for c in near if c != a and (a, c) not in known and (a, c) not in used]
            if cands:
                break
        same_class = [c for c in cands if atc2.get(c, set()) & atc2.get(b, set())]
        c = rng.choice(same_class or cands)
        used |= {(a, c), (c, a)}
        rows.append((a, c))
    return np.array(rows)


def leak_baselines(pairs, labels, tr, te):
    tp = pairs[tr][labels[tr] == 1]
    cnt = Counter(tp[:, 0]) + Counter(tp[:, 1])
    f1 = np.array([cnt[d] for d in pairs[te][:, 0]], float)
    f2 = np.array([cnt[d] for d in pairs[te][:, 1]], float)
    y = labels[te]
    return {'slot1_count': roc_auc_score(y, f1), 'slot2_count': roc_auc_score(y, f2),
            'sum_count': roc_auc_score(y, f1 + f2), 'min_count': roc_auc_score(y, np.minimum(f1, f2))}


def build_matched_pairs(db_engine):
    """Positives + popularity-matched negatives (1:1), each pair in random order, shuffled."""
    rng = np.random.default_rng(SEED)
    positive_df = load_positive_pairs(db_engine)
    pos = positive_df[['id1', 'id2']].values
    neg = matched_negatives(positive_df, db_engine, SEED)
    pairs = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.float32)
    flip = rng.random(len(pairs)) < .5                      # random order for every pair
    pairs[flip] = pairs[flip][:, ::-1]
    perm = rng.permutation(len(pairs))
    return pairs[perm], labels[perm], pos, neg


def run():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = build_hetero_data()
    db_engine = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_ids = all_drugs_df['id'].values
    drug_to_idx = {did: i for i, did in enumerate(drug_ids)}

    pairs, labels, pos, neg = build_matched_pairs(db_engine)

    deg = Counter(pos[:, 0]) + Counter(pos[:, 1])
    check = {'negatives_partner_in_documented_pairs': float(np.mean([deg[c] > 0 for c in neg[:, 1]])),
             'mean_partner_count_positive_b': float(np.mean([deg[b] for b in pos[:, 1]])),
             'mean_partner_count_negative_c': float(np.mean([deg[c] for c in neg[:, 1]]))}
    print(check)

    real_pheno = set(load_pkl(settings.HIN_PHENOTYPIC_FEATURES))
    xg, xp = data['drug'].x_genomic, data['drug'].x_pheno
    has_pheno = (xp.abs().sum(1) > 0).numpy()
    pheno_group = np.where([d in real_pheno for d in drug_ids], 'real record',
                           np.where(has_pheno, 'ATC average', 'learned null'))

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    folds, alphas = [], []
    for fold, (tr, te) in enumerate(skf.split(pairs, labels), 1):
        print(f'── Fold {fold}/{K_FOLDS}')
        torch.manual_seed(SEED + fold)
        model = DrugSafetyHAN(genomic_dim=data.genomic_dims, pheno_dim=data.pheno_dims,
                              hidden_dim=HIDDEN).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        train_one_fold(model, optimizer, nn.BCEWithLogitsLoss(), pairs[tr], labels[tr],
                       data, drug_to_idx, DEVICE)
        p_ab = score(model, pairs[te], data, drug_to_idx)
        p_ba = score(model, pairs[te], data, drug_to_idx, swap=True)
        m = calculate_ddi_metrics(labels[te], p_ab)
        m_avg = calculate_ddi_metrics(labels[te], (p_ab + p_ba) / 2)
        folds.append({'AUROC': m['AUROC'], 'AUPR': m['AUPR'], 'EF@1%': m['EF@1%'],
                      'AUROC_reversed_order': roc_auc_score(labels[te], p_ba),
                      'AUROC_both_orders_avg': m_avg['AUROC'], 'AUPR_both_orders_avg': m_avg['AUPR'],
                      'EF@1%_both_orders_avg': m_avg['EF@1%'],
                      'mean_abs_order_diff': float(np.mean(np.abs(p_ab - p_ba))),
                      **leak_baselines(pairs, labels, tr, te)})
        alphas.append(drug_attention(model, xg, xp))
        print('   ' + '  '.join(f'{k}={v:.4f}' for k, v in folds[-1].items()))

    a = np.stack(alphas).mean(0)
    report = {
        'protocol': f'evaluate_gnn_kfold.py with popularity-matched, order-randomised negatives, on {DEVICE}',
        'negatives_check': check,
        'mean': {k: float(np.mean([f[k] for f in folds])) for k in folds[0]},
        'sd': {k: float(np.std([f[k] for f in folds])) for k in folds[0]},
        'per_fold': folds,
        'A1_alpha_protein_by_side_effect_group': {g: float(a[pheno_group == g].mean())
                                                 for g in ['real record', 'ATC average', 'learned null']},
    }
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tier4_matched_negatives.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ['negatives_check', 'mean', 'sd',
                                             'A1_alpha_protein_by_side_effect_group']}, indent=2))


if __name__ == '__main__':
    run()
