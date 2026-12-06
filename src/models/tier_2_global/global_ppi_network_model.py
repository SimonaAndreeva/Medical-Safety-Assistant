import os
import sys
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Ensure src is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings

class GlobalPPINetworkModel:
    """
    Tier 2: GLOBAL Human Interactome 
    Loads the massive footprint matrix precomputed by `precompute_global_ppi_rwr.py`.
    O(1) dictionary mapping to O(N^2) Matrix Cosine Similarity.
    """
    def __init__(self):
        self.embeddings_path = settings.GLOBAL_NETWORK_FEATURES
        self.drug_ids = []
        self.embeddings_matrix = None
        self.idx_map = {}
        
        self._load_features()
        
    def _load_features(self):
        if not os.path.exists(self.embeddings_path):
            raise FileNotFoundError(f"Missing Global PPI features at {self.embeddings_path}. Run precompute_global_ppi_rwr.py first.")
            
        with open(self.embeddings_path, 'rb') as f:
            data = pickle.load(f)
            
        self.drug_ids = data['drug_ids']
        self.embeddings_matrix = data['vectors']
        self.idx_map = {d_id: idx for idx, d_id in enumerate(self.drug_ids)}
        
        mem_mb = self.embeddings_matrix.nbytes / (1024 * 1024)
        print(f"🌍 Tier 2 GLOBAL PPI Model Initialized: {len(self.drug_ids)} footprints across {self.embeddings_matrix.shape[1]} proteins ({mem_mb:.2f} MB)")

    def get_network_similarity(self, query_id_list, database_id_list):
        """
        Batch computes Network Cosine Similarity across the massive 10k-dimension space.
        """
        results = np.zeros((len(query_id_list), len(database_id_list)), dtype=np.float32)
        
        q_indices = [(i, self.idx_map[q_id]) for i, q_id in enumerate(query_id_list) if q_id in self.idx_map]
        d_indices = [(j, self.idx_map[d_id]) for j, d_id in enumerate(database_id_list) if d_id in self.idx_map]
        
        if not q_indices or not d_indices:
            return results
            
        valid_q_idx = [idx for _, idx in q_indices]
        valid_d_idx = [idx for _, idx in d_indices]
        
        q_vectors = self.embeddings_matrix[valid_q_idx]
        d_vectors = self.embeddings_matrix[valid_d_idx]
        
        # O(batch_q * batch_d * num_proteins)
        cosine_scores = cosine_similarity(q_vectors, d_vectors)
        
        valid_q_original_idx = [i for i, _ in q_indices]
        valid_d_original_idx = [j for j, _ in d_indices]
        
        for q_i, original_q in enumerate(valid_q_original_idx):
            for d_j, original_d in enumerate(valid_d_original_idx):
                results[original_q, original_d] = cosine_scores[q_i, d_j]
                
        return results
