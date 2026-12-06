import os
import sys
import pickle
import argparse
import numpy as np
from tqdm import tqdm

# Ensure src is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import settings
from src.models.tier_2_global.global_ppi_graph_builder import GlobalPPIGraphBuilder
from src.models.tier_2_network.rwr import RWR

def precompute_global_ppi_embeddings(restart_prob):
    """
    Offline script to compute the RWR steady-state biological footprint for 
    the ENTIRE HUMAN INTERACTOME (20,000+ proteins).
    Saves to the isolated global path.
    """
    print(f"🚀 Precomputing MASSIVE GLOBAL PPI Embeddings with Restart Probability = {restart_prob}...")
    
    # 1. Initialize the massive offline graph builder (reads from global table)
    model = GlobalPPIGraphBuilder(db_url=settings.DB_URL)
    
    # 2. Identify valid drugs
    df_targets = model.drug_targets
    df_targets['valid'] = df_targets['target_uniprot_id'].isin(model.node_to_idx)
    valid_drugs = df_targets[df_targets['valid']]['drug_id'].unique()
    
    num_drugs = len(valid_drugs)
    print(f"✅ Found {num_drugs} drugs with valid targets in the VAST Biological network.")
    if num_drugs == 0:
        return
        
    num_nodes = model.num_nodes
    # Now (Drugs x 20,000)
    embeddings = np.zeros((num_drugs, num_nodes), dtype=np.float32)
    drug_id_list = []
    
    print("\n🚶‍♂️ Running Global Random Walks... (This may take several minutes)")
    for i, drug_id in enumerate(tqdm(valid_drugs, desc="Computing Global RWR Footprints")):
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
        
    # 4. Save to isolated global features path
    output_path = settings.GLOBAL_NETWORK_FEATURES
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    payload = {
        'drug_ids': drug_id_list,
        'vectors': embeddings,
        'metadata': {
            'num_nodes': num_nodes,
            'rwr_restart_prob': restart_prob,
            'hub_penalization': 'alpha=1.0'
        }
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(payload, f)
        
    memory_mb = embeddings.nbytes / (1024 * 1024)
    print(f"💾 Saved {num_drugs} VAST continuous graph embeddings ({memory_mb:.2f} MB) to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute GLOBAL PPI Features")
    parser.add_argument("--restart_prob", type=float, default=settings.PPI_RWR_RESTART_PROB)
    args = parser.parse_args()
    
    precompute_global_ppi_embeddings(args.restart_prob)
