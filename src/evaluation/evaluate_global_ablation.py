"""
Ablation Study — Global Interactome Model Evaluation
====================================================
Compares all baseline conditions against the massive 20,000-node Global PPI network.

    Condition A: Chemical model only
    Condition B: Phenotypic model only
    Condition C: Fused model
    Condition D: Tier 2 Local PPI (798 proteins)
    Condition E: Tier 2 GLOBAL PPI (20k+ proteins, Hub-penalized)

Usage:
    python src/evaluation/evaluate_global_ablation.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import settings
from src.models.tier_1_similarity.advanced_fusion import AdvancedFusionModel
from src.models.tier_2_network.ppi_network_model import PPINetworkModel
from src.models.tier_2_global.global_ppi_network_model import GlobalPPINetworkModel
from src.evaluation.metrics import calculate_ddi_metrics
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, sample_negative_pairs, N_SEEDS, EF_FRACTION

BATCH_SIZE = 512

def compute_global_scores(eval_df, model, global_model):
    """Compute pairwise similarity scores for all 5 conditions."""
    n = len(eval_df)
    chemical_scores   = np.zeros(n)
    phenotypic_scores = np.zeros(n)
    fused_scores      = np.zeros(n)
    local_net_scores  = np.zeros(n)
    global_net_scores = np.zeros(n)

    query_smiles_all    = eval_df['smiles1'].tolist()
    database_smiles_all = eval_df['smiles2'].tolist()
    query_ids_all       = eval_df['id1'].tolist()
    database_ids_all    = eval_df['id2'].tolist()

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)

        q_smiles  = query_smiles_all[start:end]
        d_smiles  = database_smiles_all[start:end]
        q_ids     = query_ids_all[start:end]
        d_ids     = database_ids_all[start:end]

        # Condition A
        chem_matrix = model.get_chemical_similarity(q_smiles, d_smiles)
        chemical_scores[start:end] = np.diag(chem_matrix) if len(np.array(chem_matrix).shape) == 2 else np.array(chem_matrix).flatten()

        # Condition B
        pheno_matrix = model.get_phenotypic_similarity(q_ids, d_ids)
        phenotypic_scores[start:end] = np.diag(pheno_matrix) if len(np.array(pheno_matrix).shape) == 2 else np.array(pheno_matrix).flatten()

        # Condition C
        drugs_query    = [{'id': i, 'smiles': s} for i, s in zip(q_ids, q_smiles)]
        drugs_database = [{'id': i, 'smiles': s} for i, s in zip(d_ids, d_smiles)]
        fused_scores[start:end] = np.array(model.predict_fusion_score(drugs_query, drugs_database)).flatten()

        # Condition D
        net_matrix = model.ppi_model.get_network_similarity(q_ids, d_ids)
        local_net_scores[start:end] = np.diag(net_matrix) if len(np.array(net_matrix).shape) == 2 else np.array(net_matrix).flatten()

        # Condition E (NEW)
        global_matrix = global_model.get_network_similarity(q_ids, d_ids)
        global_net_scores[start:end] = np.diag(global_matrix) if len(np.array(global_matrix).shape) == 2 else np.array(global_matrix).flatten()

    return {
        'A: Chemical Only':    chemical_scores,
        'B: Phenotypic Only':  phenotypic_scores,
        'C: Tier 1 Fused':     fused_scores,
        'D: Tier 2 Local PPI': local_net_scores,
        'E: Tier 2 GLOBAL PPI': global_net_scores
    }

def run_single_seed(positive_df, all_drugs_df, model, global_model, seed):
    print(f"\n🎲 Seed {seed}...")
    negative_df = sample_negative_pairs(positive_df, all_drugs_df, seed)
    eval_df     = pd.concat([positive_df, negative_df], ignore_index=True)
    y_true      = eval_df['label'].values

    scores_by_condition = compute_global_scores(eval_df, model, global_model)

    seed_results = {}
    for condition_name, y_scores in scores_by_condition.items():
        metrics = calculate_ddi_metrics(y_true, y_scores, ef_fraction=EF_FRACTION)
        seed_results[condition_name] = metrics

    return seed_results

def run_global_ablation():
    print("\n" + "=" * 60)
    print("🌍 GLOBAL INTERACTOME ABLATION STUDY")
    print("=" * 60)

    db_engine = create_engine(settings.DB_URL)

    print("\n📦 Loading Fusion, Local PPI, and Global PPI Models...")
    model = AdvancedFusionModel()
    model.ppi_model = PPINetworkModel()
    global_model = GlobalPPINetworkModel()

    positive_df  = load_positive_pairs(db_engine)
    all_drugs_df = load_all_drugs(db_engine)

    all_seed_results = []
    total_start = time.perf_counter()

    for seed in range(N_SEEDS):
        res = run_single_seed(positive_df, all_drugs_df, model, global_model, seed)
        all_seed_results.append(res)
        
        # Fast print to see early seed success:
        print(f"Condition E (Global PPI) -> AUROC: {res['E: Tier 2 GLOBAL PPI']['AUROC']:.4f} | AUPR: {res['E: Tier 2 GLOBAL PPI']['AUPR']:.4f}")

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
    print(f"   GLOBAL ABLATION RESULTS  —  mean ± std (seeds={N_SEEDS})")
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
    run_global_ablation()
