"""
Tiers 1–3 on the popularity-matched negatives
=============================================
Scores the exact pairs and 5 folds used by evaluate_gnn_kfold_matched.py, so all four tiers are
compared on one setup: 1:1, every negative partner appears in documented pairs with a matched number
of partners, every pair in random order. Tiers 1–3 are not trained, so each fold is just a test slice;
the same leak baselines are reported for reference.

  Tier 1  chemical (Tanimoto) · side effects (cosine) · fusion with chemical fallback  (AdvancedFusionModel)
  Tier 2  PPI random-walk footprints, cosine                                           (PPINetworkModel)
  Tier 3  meta-path footprints, cosine: D-P-P-D and D-S-D (the files Tier 4 reads)

Usage:  python -m src.evaluation.evaluate_tiers_matched
Writes: outputs/tiers_matched_negatives.json
"""

import json, os, sys
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.evaluation.evaluate_gnn_kfold_matched import build_matched_pairs, leak_baselines  # installs HeteroData stand-in
from src.config import settings
from src.data.pyg_dataset import load_pkl
from src.models.tier_1_similarity.advanced_fusion import AdvancedFusionModel
from src.models.tier_2_network.ppi_network_model import PPINetworkModel
from src.evaluation.evaluate_ablation import load_all_drugs
from src.evaluation.evaluate_gnn_kfold import K_FOLDS, SEED
from src.evaluation.metrics import calculate_ddi_metrics

CHUNK = 512


def diag(m):
    m = np.array(m)
    return np.diag(m) if m.ndim == 2 else m.flatten()


def footprint_cosine(path, pairs):
    """Cosine of two drugs' footprints; 0 when either drug has none (as the tier models do)."""
    vec = load_pkl(path)
    out = np.zeros(len(pairs))
    for k, (a, b) in enumerate(pairs):
        if a in vec and b in vec:
            u, v = vec[a], vec[b]
            n = np.linalg.norm(u) * np.linalg.norm(v)
            out[k] = float(u @ v / n) if n else 0.0
    return out


def run():
    db_engine = create_engine(settings.DB_URL)
    smiles = dict(load_all_drugs(db_engine)[['id', 'smiles']].values)
    pairs, labels, _, _ = build_matched_pairs(db_engine)

    tier1 = AdvancedFusionModel()
    tier2 = PPINetworkModel()
    scores = {k: np.zeros(len(pairs)) for k in
              ['Tier 1 chemical', 'Tier 1 side effects', 'Tier 1 fusion', 'Tier 2 topology']}
    for s in range(0, len(pairs), CHUNK):
        q, d = pairs[s:s + CHUNK, 0].tolist(), pairs[s:s + CHUNK, 1].tolist()
        qs, ds = [smiles[i] for i in q], [smiles[i] for i in d]
        scores['Tier 1 chemical'][s:s + CHUNK] = diag(tier1.get_chemical_similarity(qs, ds))
        scores['Tier 1 side effects'][s:s + CHUNK] = diag(tier1.get_phenotypic_similarity(q, d))
        scores['Tier 1 fusion'][s:s + CHUNK] = np.array(tier1.predict_fusion_score(
            [{'id': i, 'smiles': x} for i, x in zip(q, qs)],
            [{'id': i, 'smiles': x} for i, x in zip(d, ds)])).flatten()
        scores['Tier 2 topology'][s:s + CHUNK] = diag(tier2.get_network_similarity(q, d))
    scores['Tier 3 protein route (D-P-P-D)'] = footprint_cosine(settings.HIN_GENOMIC_FEATURES, pairs)
    scores['Tier 3 side-effect route (D-S-D)'] = footprint_cosine(settings.HIN_PHENOTYPIC_FEATURES, pairs)

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    per_tier = {k: [] for k in scores}
    leaks = []
    for tr, te in skf.split(pairs, labels):
        for k, v in scores.items():
            m = calculate_ddi_metrics(labels[te], v[te])
            per_tier[k].append({'AUROC': m['AUROC'], 'AUPR': m['AUPR'], 'EF@1%': m['EF@1%'],
                                'coverage': float(np.mean(v[te] != 0))})
        leaks.append(leak_baselines(pairs, labels, tr, te))

    def agg(rows):
        return {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows])), 4)]
                for k in rows[0]}

    tier4 = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tier4_matched_negatives.json')
    report = {'protocol': 'pairs and folds of evaluate_gnn_kfold_matched.py; values are [mean, sd] over 5 folds',
              'tiers': {k: agg(v) for k, v in per_tier.items()},
              'leak_baselines': agg(leaks)}
    if os.path.exists(tier4):
        t4 = json.load(open(tier4, encoding='utf-8'))
        report['tiers']['Tier 4 attention (trained)'] = {
            k: [round(t4['mean'][k], 4), round(t4['sd'][k], 4)] for k in ['AUROC', 'AUPR', 'EF@1%']}
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'tiers_matched_negatives.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
