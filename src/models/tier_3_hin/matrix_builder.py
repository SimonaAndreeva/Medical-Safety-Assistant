import sys
import os
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sqlalchemy import create_engine

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../..'))
sys.path.append(project_root)

from src.config import settings
from src.models.tier_3_hin.hin_meta_path_builder import HinMetaPathBuilder

def build_heterogeneous_network():
    print("STARTING PIPELINE: Build Optimized Drug-Drug HIN Transition Matrix...")

    # 1. Load Chemical Data
    print("   -> Loading Chemical Similarity Matrix...")
    if not os.path.exists(settings.CHEMICAL_FEATURES):
        print("Error: Chemical features not found.")
        return

    with open(settings.CHEMICAL_FEATURES, 'rb') as f:
        df_chem = pickle.load(f)
    
    drug_ids = df_chem.index.tolist()
    n_drugs = len(drug_ids)
    print(f"   -> Loaded {n_drugs} Drugs.")

    # 2. Build Genomic Meta-path (D-P-P-D)
    print("   -> Loading Genomic Meta-path (D-P-P-D)...")
    builder = HinMetaPathBuilder()
    M_DPPD_norm, unique_drugs, unique_proteins = builder.build_genomic_meta_path()
    
    # We must align unique_drugs from HIN builder with our master drug_ids list
    # Create a mapping from drug_id to its index in unique_drugs
    hin_drug_idx = {d: i for i, d in enumerate(unique_drugs)}
    
    # Construct a sparse matrix for M_DPPD aligned with master drug_ids
    row_indices = []
    col_indices = []
    data_values = []
    
    for i, d_a in enumerate(drug_ids):
        if d_a not in hin_drug_idx:
            continue
        idx_a = hin_drug_idx[d_a]
        
        # Get the row slice from M_DPPD_norm
        row_slice = M_DPPD_norm[idx_a]
        # Iterate over non-zero elements
        cols = row_slice.indices
        data = row_slice.data
        
        for idx_b, val in zip(cols, data):
            d_b = unique_drugs[idx_b]
            if d_b in drug_ids:
                row_indices.append(i)
                col_indices.append(drug_ids.index(d_b))
                data_values.append(val)
                
    A_genomic = sp.csr_matrix((data_values, (row_indices, col_indices)), shape=(n_drugs, n_drugs))

    # 3. Build Chemical Similarity Matrix (A_dd) aligned with master drug_ids
    print("   -> Building Chemical Adjacency Block...")
    from src.models.tier_1_similarity.chemical_sim import SimilarityEngine
    
    drug_vectors = df_chem.values
    A_dd = sp.lil_matrix((n_drugs, n_drugs), dtype=float)
    
    # Compute similarity and threshold at 0.3
    sim_matrix = SimilarityEngine.calculate_tanimoto(drug_vectors, drug_vectors)
    sim_matrix[sim_matrix < 0.3] = 0.0
    A_dd[:, :] = sim_matrix
    
    A_dd.setdiag(0.0) # Avoid self-loop bias in transition matrix
    A_dd = A_dd.tocsr()
    
    # Row-normalize A_dd
    row_sums_dd = np.array(A_dd.sum(axis=1)).flatten()
    row_sums_dd[row_sums_dd == 0] = 1.0
    A_dd_norm = sp.diags(1.0 / row_sums_dd) * A_dd

    # 4. Unify Modalities into a single Drug-Drug transition matrix
    # T_HIN = 0.5 * A_dd_norm + 0.5 * A_genomic
    print("   -> Combining Chemical and Genomic pathways into transition matrix...")
    T_HIN = 0.5 * A_dd_norm + 0.5 * A_genomic
    
    # Ensure diagonals are 0, and row-normalize to keep it stochastic
    T_HIN = T_HIN.tolil()
    T_HIN.setdiag(0.0)
    T_HIN = T_HIN.tocsr()
    
    row_sums_t = np.array(T_HIN.sum(axis=1)).flatten()
    row_sums_t[row_sums_t == 0] = 1.0
    transition_matrix = sp.diags(1.0 / row_sums_t) * T_HIN

    # 5. Save Results
    output_dir = os.path.dirname(settings.NETWORK_FEATURES)
    matrix_path = os.path.join(output_dir, 'hin_transition_matrix.npz')
    mapping_path = os.path.join(output_dir, 'hin_mapping.pkl')
    
    sp.save_npz(matrix_path, transition_matrix)
    
    mapping = {
        'drug_ids': drug_ids,
        'proteins': [],
        'drug_to_idx': {d: i for i, d in enumerate(drug_ids)},
        'prot_to_idx': {},
        'n_drugs': n_drugs,
        'n_proteins': 0
    }
    
    with open(mapping_path, 'wb') as f:
        pickle.dump(mapping, f)
 
    print(f"HIN Construction Complete! Saved to {matrix_path}")

if __name__ == "__main__":
    build_heterogeneous_network()