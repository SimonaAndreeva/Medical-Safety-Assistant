"""
Ablation Study — Tier 3 Heterogeneous Meta-Path Evaluation
==========================================================
Compares the state-of-the-art Tier 3 HIN Genomic Matrix against the Tier 2 Global Baseline.

    Condition E: Tier 2 GLOBAL PPI
    Condition F: Tier 3 HIN GENOMIC META-PATH (D-P-P-D)

Usage:
    python src/evaluation/evaluate_hin_ablation.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import settings
from src.models.tier_2_global.global_ppi_network_model import GlobalPPINetworkModel
from src.models.tier_3_hin.hin_network_model import HINGenomicNetworkModel
from src.models.tier_3_hin.hin_pheno_network_model import HINPhenotypicNetworkModel
from src.evaluation.metrics import calculate_ddi_metrics
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, sample_negative_pairs, N_SEEDS, EF_FRACTION

BATCH_SIZE = 512

def compute_hin_scores(eval_df, global_model, hin_genomic_model, hin_pheno_model):
    n = len(eval_df)
    global_net_scores = np.zeros(n)
    hin_genomic_scores = np.zeros(n)
    hin_pheno_scores = np.zeros(n)

    query_ids_all    = eval_df['id1'].tolist()
    database_ids_all = eval_df['id2'].tolist()

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        q_ids = query_ids_all[start:end]
        d_ids = database_ids_all[start:end]

        # Condition E
        global_matrix = global_model.get_network_similarity(q_ids, d_ids)
        global_net_scores[start:end] = np.diag(global_matrix) if len(np.array(global_matrix).shape) == 2 else np.array(global_matrix).flatten()

        # Condition F (HIN Genomic)
        hin_genomic_matrix = hin_genomic_model.get_network_similarity(q_ids, d_ids)
        hin_genomic_scores[start:end] = np.diag(hin_genomic_matrix) if len(np.array(hin_genomic_matrix).shape) == 2 else np.array(hin_genomic_matrix).flatten()
        
        # Condition G (HIN Phenotypic)
        hin_pheno_matrix = hin_pheno_model.get_network_similarity(q_ids, d_ids)
        hin_pheno_scores[start:end] = np.diag(hin_pheno_matrix) if len(np.array(hin_pheno_matrix).shape) == 2 else np.array(hin_pheno_matrix).flatten()

    return {
        'E: Tier 2 GLOBAL PPI': global_net_scores,
        'F: Tier 3 HIN GENOMIC': hin_genomic_scores,
        'G: Tier 3 HIN PHENOTYPIC': hin_pheno_scores
    }

def run_single_seed(positive_df, all_drugs_df, global_model, hin_genomic_model, hin_pheno_model, seed):
    print(f"\n🎲 Seed {seed}...")
    negative_df = sample_negative_pairs(positive_df, all_drugs_df, seed)
    eval_df     = pd.concat([positive_df, negative_df], ignore_index=True)
    y_true      = eval_df['label'].values

    scores_by_condition = compute_hin_scores(eval_df, global_model, hin_genomic_model, hin_pheno_model)

    seed_results = {}
    for condition_name, y_scores in scores_by_condition.items():
        metrics = calculate_ddi_metrics(y_true, y_scores, ef_fraction=EF_FRACTION)
        seed_results[condition_name] = metrics

    return seed_results

def run_hin_ablation():
    print("\n" + "=" * 60)
    print("🌍 HETEROGENEOUS INFORMATION NETWORK (HIN) ABLATION")
    print("=" * 60)

    db_engine = create_engine(settings.DB_URL)

    print("\n📦 Loading Tier 2 and Tier 3 Models...")
    global_model = GlobalPPINetworkModel()
    hin_genomic_model = HINGenomicNetworkModel()
    hin_pheno_model = HINPhenotypicNetworkModel()

    positive_df  = load_positive_pairs(db_engine)
    all_drugs_df = load_all_drugs(db_engine)

    all_seed_results = []
    
    for seed in range(N_SEEDS):
        res = run_single_seed(positive_df, all_drugs_df, global_model, hin_genomic_model, hin_pheno_model, seed)
        all_seed_results.append(res)
        print(f"Condition F (HIN Genomic) -> AUROC: {res['F: Tier 3 HIN GENOMIC']['AUROC']:.4f} | AUPR: {res['F: Tier 3 HIN GENOMIC']['AUPR']:.4f}")
        print(f"Condition G (HIN Phenotypic) -> AUROC: {res['G: Tier 3 HIN PHENOTYPIC']['AUROC']:.4f} | AUPR: {res['G: Tier 3 HIN PHENOTYPIC']['AUPR']:.4f}")

    # Process and print aggregated
    aggregated = {}
    conditions = list(all_seed_results[0].keys())
    metric_keys = list(all_seed_results[0][conditions[0]].keys())
    
    for condition in conditions:
        aggregated[condition] = {}
        for metric in metric_keys:
            vals = [run[condition][metric] for run in all_seed_results]
            aggregated[condition][metric] = {'mean': round(np.mean(vals), 4), 'std': round(np.std(vals), 4)}

    print("\n=======================================================")
    print(f"   HIN ABLATION RESULTS  —  mean ± std (seeds={N_SEEDS})")
    print("=======================================================")
    header = f"{'Condition':<25}" + "".join(f"{m:>22}" for m in metric_keys)
    print(header)
    print("-" * 90)
    
    for condition, m_dict in aggregated.items():
        row = f"{condition:<25}"
        for metric in metric_keys:
            row += f"{m_dict[metric]['mean']:.4f} ± {m_dict[metric]['std']:.4f}".rjust(22)
        print(row)

if __name__ == "__main__":
    run_hin_ablation()
