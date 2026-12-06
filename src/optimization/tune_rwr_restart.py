import os
import sys
import pickle
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from sqlalchemy import create_engine

# --- Project root on sys.path ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import settings
from src.models.tier_1_similarity.advanced_fusion import AdvancedFusionModel
from src.models.tier_2_network.ppi_network_model import PPINetworkModel
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, run_single_seed, aggregate_results

def run_rwr_grid_search():
    print("=" * 60)
    print("   RWR HYPERPARAMETER GRID SEARCH (RESTART PROBABILITY)")
    print("=" * 60)
    
    # 1. Define the search space
    r_values = [0.10, 0.30, 0.50, 0.70, 0.85, 0.95]
    
    db_engine    = create_engine(settings.DB_URL)
    positive_df  = load_positive_pairs(db_engine)
    all_drugs_df = load_all_drugs(db_engine)

    if len(positive_df) == 0:
        print("❌ No positive pairs found in the database.")
        return

    # Hold out 20% of positives from tuning — select r on the tuning split only
    from sklearn.model_selection import train_test_split as _tts
    tune_df, holdout_df = _tts(positive_df, test_size=0.2, random_state=0)
    print(f"📊 Tuning on {len(tune_df)} positives | Holding out {len(holdout_df)} positives")

    fused_model = AdvancedFusionModel()

    results = []

    # We only need 2 seeds per param to get a solid heuristic without taking forever
    TEST_SEEDS = 2

    # 2. Sweep across restart probabilities
    for r in r_values:
        print(f"\n\n⚙️ Currently Testing: Restart Probability [ r = {r} ]")
        
        # Update the parameter dynamically and regenerate the matrix
        settings.PPI_RWR_RESTART_PROB = r
        
        # Call the precomputation externally
        cmd = f"python src/evaluation/precompute_ppi_rwr.py --restart_prob {r}"
        os.system(cmd)
        
        # Initialize the fresh network model
        try:
            ppi_model = PPINetworkModel()
            fused_model.ppi_model = ppi_model
        except Exception as e:
            print(f"Failed to load fresh PPI model: {e}")
            continue
            
        all_seed_results = []
        for seed in range(TEST_SEEDS):
            # Evaluate only on the tuning split — holdout_df is never seen during selection
            seed_result = run_single_seed(tune_df, all_drugs_df, fused_model, seed=seed)
            all_seed_results.append(seed_result)
            
        agg = aggregate_results(all_seed_results)
        
        # We only care about how Condition D (Tier 2 PPI) performed
        if 'D: Tier 2 PPI RWR' in agg:
            auroc = agg['D: Tier 2 PPI RWR']['AUROC']['mean']
            aupr = agg['D: Tier 2 PPI RWR']['AUPR']['mean']
            ef = agg['D: Tier 2 PPI RWR']['EF@1%']['mean']
            results.append({'r': r, 'AUROC': auroc, 'AUPR': aupr, 'EF1%': ef})
            print(f"✅ r={r} -> AUROC: {auroc:.4f} | AUPR: {aupr:.4f}")
            
    print("\n\n" + "=" * 60)
    print("🏆 FINAL GRID SEARCH RESULTS")
    print("=" * 60)
    df_results = pd.DataFrame(results).sort_values(by='AUROC', ascending=False)
    print(df_results.to_string(index=False))

if __name__ == "__main__":
    run_rwr_grid_search()
