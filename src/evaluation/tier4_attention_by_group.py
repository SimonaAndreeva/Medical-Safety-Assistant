"""
Per-drug attention of the presented Tier 4 model (order-free pair encoder, 100 epochs, matched negatives)
======================================================================================================
Trains fold 1 of the strict 5-fold split (same pairs, folds and seeds as tier4_fix_and_controls.py) and
reports α on the protein route, grouped by what side-effect data each drug has.

Usage:  python -m src.evaluation.tier4_attention_by_group
Writes: outputs/tier4_attention_by_group.json
"""

import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sqlalchemy import create_engine
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.evaluation.tier4_fix_and_controls import SymmetricHAN, build_matched_pairs  # installs HeteroData stand-in
from src.evaluation.analyze_tier4_attention import drug_attention
from src.config import settings
from src.data.pyg_dataset import build_hetero_data, load_pkl
from src.evaluation.evaluate_ablation import load_all_drugs
from src.evaluation.evaluate_gnn_kfold import K_FOLDS, HIDDEN, LR, SEED, DEVICE
import src.evaluation.evaluate_gnn_kfold as kfold


def run():
    torch.manual_seed(SEED); np.random.seed(SEED)
    db = create_engine(settings.DB_URL)
    drug_ids = load_all_drugs(db)['id'].values
    idx = {d: i for i, d in enumerate(drug_ids)}
    pairs, labels, _, _ = build_matched_pairs(db)
    data = build_hetero_data()
    xg, xp = data['drug'].x_genomic, data['drug'].x_pheno

    real = set(load_pkl(settings.HIN_PHENOTYPIC_FEATURES))
    has_p = (xp.abs().sum(1) > 0).numpy()
    has_g = (xg.abs().sum(1) > 0).numpy()
    group = np.where([d in real for d in drug_ids], 'real record', np.where(has_p, 'ATC average', 'no record'))

    tr, _ = next(StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED).split(pairs, labels))
    kfold.EPOCHS = 100
    torch.manual_seed(SEED + 1)
    model = SymmetricHAN(genomic_dim=data.genomic_dims, pheno_dim=data.pheno_dims, hidden_dim=HIDDEN).to(DEVICE)
    model.classifier[0] = nn.Linear(2 * HIDDEN, HIDDEN).to(DEVICE)
    kfold.train_one_fold(model, optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5),
                         nn.BCEWithLogitsLoss(), pairs[tr], labels[tr], data, idx, DEVICE)
    a = drug_attention(model, xg, xp)

    def summ(m):
        return {'drugs': int(m.sum()), 'alpha_protein_mean': round(float(a[m].mean()), 3),
                'q10_q90': [round(float(np.quantile(a[m], .1)), 3), round(float(np.quantile(a[m], .9)), 3)]}
    report = {'model': 'order-free pair encoder, 100 epochs, matched negatives, fold 1',
              'by_side_effect_data': {g: summ(group == g) for g in ['real record', 'ATC average', 'no record']},
              'by_protein_data': {'has protein footprint': summ(has_g), 'no protein footprint': summ(~has_g)}}
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tier4_attention_by_group.json')
    json.dump(report, open(out, 'w', encoding='utf-8'), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
