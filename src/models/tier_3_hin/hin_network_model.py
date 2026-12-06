import os
import sys
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from src.config import settings

class HINGenomicNetworkModel:
    """
    Loads the Tier 3 HIN Genomic Meta-Path footprints (D-P-P-D).
    Calculates Cosine Similarity over the 12,961-dimensional geometric space.
    """
    def __init__(self):
        self.embeddings_path = settings.HIN_GENOMIC_FEATURES
        self.drug_ids = []
        self.embeddings_matrix = None
        self.idx_map = {}
        
        self._load_features()
        
    def _load_features(self):
        if not os.path.exists(self.embeddings_path):
            raise FileNotFoundError(f"Missing HIN features at {self.embeddings_path}. Run precompute_hin_genomic_rwr.py first.")
            
        with open(self.embeddings_path, 'rb') as f:
            data = pickle.load(f)
            
        self.drug_ids = data['drug_ids']
        self.embeddings_matrix = data['vectors']
        self.idx_map = {d_id: idx for idx, d_id in enumerate(self.drug_ids)}
        
        mem_mb = self.embeddings_matrix.nbytes / (1024 * 1024)
        print(f"🌍 Tier 3 HIN GENOMIC Model Initialized: {len(self.drug_ids)} Meta-Path footprints across {self.embeddings_matrix.shape[1]} Node Dimensions ({mem_mb:.2f} MB)")

    def get_network_similarity(self, query_id_list, database_id_list):
        results = np.zeros((len(query_id_list), len(database_id_list)), dtype=np.float32)
        
        q_indices = [(i, self.idx_map[q_id]) for i, q_id in enumerate(query_id_list) if q_id in self.idx_map]
        d_indices = [(j, self.idx_map[d_id]) for j, d_id in enumerate(database_id_list) if d_id in self.idx_map]
        
        if not q_indices or not d_indices:
            return results
            
        valid_q_idx = [idx for _, idx in q_indices]
        valid_d_idx = [idx for _, idx in d_indices]
        
        q_vectors = self.embeddings_matrix[valid_q_idx]
        d_vectors = self.embeddings_matrix[valid_d_idx]
        
        cosine_scores = cosine_similarity(q_vectors, d_vectors)
        
        valid_q_original_idx = [i for i, _ in q_indices]
        valid_d_original_idx = [j for j, _ in d_indices]
        
        for q_i, original_q in enumerate(valid_q_original_idx):
            for d_j, original_d in enumerate(valid_d_original_idx):
                results[original_q, original_d] = cosine_scores[q_i, d_j]
                
        return results
