import os
import sys
import pickle
import numpy as np
from tqdm import tqdm
import scipy.sparse as sp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings
from src.models.tier_3_hin.hin_meta_path_builder import HinMetaPathBuilder
from src.models.tier_2_network.rwr import RWR

def precompute_hin_genomic():
    print("Precomputing HIN GENOMIC (D-P-P-D) Projected Embeddings...")
    
    # 1. Build the Bipartite Block Matrix projected to Drug space
    builder = HinMetaPathBuilder()
    M_DPPD_norm, unique_drugs, unique_proteins = builder.build_genomic_meta_path()
    
    num_drugs = len(unique_drugs)
    
    # RWR Parameters
    restart_prob = 0.10  # Mathematically optimized in Stage 1
    tol = settings.PPI_RWR_TOLERANCE
    max_iter = settings.PPI_RWR_MAX_ITER
    
    # Initialize footprint matrix (Drug x Drug)
    footprints = np.zeros((num_drugs, num_drugs), dtype=np.float32)
    
    print(f"\nRunning Random Walks across {num_drugs:,} Drug Nodes... (Restart Prob: {restart_prob})")
    
    for i in tqdm(range(num_drugs), desc="Genomic HIN Footprints"):
        # The walker simply spawns directly on the Drug node itself.
        p0 = np.zeros(num_drugs, dtype=float)
        p0[i] = 1.0 
        
        # Calculate transition on the Drug x Drug projected matrix
        steady_state = RWR.calculate_rwr(M_DPPD_norm, p0, restart_prob, max_iter, tol)
        
        footprints[i, :] = steady_state.astype(np.float32)
        
    # 2. Package and Serialize
    output_path = settings.HIN_GENOMIC_FEATURES
    
    # Create dictionary: drug_id -> footprint vector
    footprint_dict = {d_id: footprints[i] for i, d_id in enumerate(unique_drugs)}
    
    with open(output_path, 'wb') as f:
        pickle.dump(footprint_dict, f)
        
    mb_size = footprints.nbytes / (1024 * 1024)
    print(f"\nSaved {num_drugs} Genomic HIN embeddings ({mb_size:.2f} MB) to {output_path}")

if __name__ == "__main__":
    precompute_hin_genomic()
