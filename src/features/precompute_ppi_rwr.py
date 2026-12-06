import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

# Ensure src is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import settings
from src.models.tier_2_network.ppi_graph_builder import PPIGraphBuilder
from src.models.tier_2_network.rwr import RWR

def precompute_ppi_embeddings(restart_prob):
    """
    Offline script to compute the Random Walk with Restart (RWR) steady-state
    biological footprint for every drug in the database that has known targets.
    """
    print(f"Precomputing PPI Embeddings with Restart Probability = {restart_prob}...")
    
    # 1. Initialize the strict offline graph builder 
    model = PPIGraphBuilder(db_url=settings.DB_URL)
    
    # 2. Identify valid drugs
    df_targets = model.drug_targets
    df_targets['valid'] = df_targets['target_uniprot_id'].isin(model.node_to_idx)
    valid_drugs = df_targets[df_targets['valid']]['drug_id'].unique()
    
    num_drugs = len(valid_drugs)
    print(f"Found {num_drugs} drugs with valid targets in the PPI network.")
    if num_drugs == 0:
        return
        
    num_nodes = model.num_nodes
    embeddings = np.zeros((num_drugs, num_nodes), dtype=np.float32)
    drug_id_list = []
    
    print("\nRunning Random Walks...")
    for i, drug_id in enumerate(tqdm(valid_drugs, desc="Computing RWR Footprints")):
        p0, target_count = model.get_drug_seed_vector(drug_id)
        
        if target_count > 0:
            footprint = RWR.calculate_rwr(
                transition_matrix=model.transition_matrix,
                initial_vector=p0,
                restart_prob=restart_prob,
                max_iter=settings.PPI_RWR_MAX_ITER,
                tol=settings.PPI_RWR_TOLERANCE
            )
            embeddings[i, :] = footprint.astype(np.float32)
            
        drug_id_list.append(drug_id)
        
    # 4. Save to disk securely, overwriting the master matrix 
    output_path = settings.NETWORK_FEATURES
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    payload = {
        'drug_ids': drug_id_list,
        'vectors': embeddings,
        'metadata': {
            'num_nodes': num_nodes,
            'rwr_restart_prob': restart_prob
        }
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(payload, f)
        
    print(f"Saved {num_drugs} continuous graph embeddings to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute PPI Features")
    parser.add_argument("--restart_prob", type=float, default=settings.PPI_RWR_RESTART_PROB, 
                        help="RWR Restart Probability (how hard signals pull back to source)")
    args = parser.parse_args()
    
    precompute_ppi_embeddings(args.restart_prob)
