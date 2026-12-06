import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pickle
import os
import sys
from sqlalchemy import create_engine
import random
from collections import defaultdict

# Ensure local imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

class DDIDataset(Dataset):
    """
    Pairwise Contrastive Learning Dataset for Drug-Drug Interactions.
    Uses degree-matched negative sampling to prevent the GNN from taking shortcuts 
    (e.g., just guessing high-degree drugs interact with everything).
    """
    def __init__(self, db_url=settings.DB_URL, 
                 genomic_path=settings.HIN_GENOMIC_FEATURES,
                 pheno_path=None, # Will default to imputed features if available
                 mode='train', val_split=0.1):
        super().__init__()
        
        print("🌍 Initializing DDI Contrastive Dataset...")
        
        if pheno_path is None:
            # Prefer imputed features to maximize density
            imputed_path = os.path.join(os.path.dirname(genomic_path), 'hin_phenotypic_imputed_features.pkl')
            if os.path.exists(imputed_path):
                pheno_path = imputed_path
            else:
                pheno_path = settings.HIN_PHENOTYPIC_FEATURES
                
        print(f"   -> Loading Genomic Features: {os.path.basename(genomic_path)}")
        self.genomic_dict = load_pkl(genomic_path)
        
        print(f"   -> Loading Phenotypic Features: {os.path.basename(pheno_path)}")
        self.pheno_dict = load_pkl(pheno_path)
        
        # Dimensions
        self.genomic_dim = len(next(iter(self.genomic_dict.values())))
        self.pheno_dim = len(next(iter(self.pheno_dict.values())))
        
        # We need a fallback zero vector for phenotypic if entirely missing (though we have imputation)
        self.zero_pheno = np.zeros(self.pheno_dim, dtype=np.float32)

        # Load Positive Edges from DB
        print("   -> Fetching DDI labels from database...")
        engine = create_engine(db_url)
        # We only consider interactions where BOTH drugs have genomic features (Tier 1 is required)
        query = "SELECT drug_a_id, drug_b_id FROM drug_interactions"
        df_edges = pd.read_sql(query, engine)
        
        valid_drugs = set(self.genomic_dict.keys())
        
        pos_edges = []
        self.adj_list = defaultdict(set)
        self.degrees = defaultdict(int)
        
        for _, row in df_edges.iterrows():
            u, v = row['drug_a_id'], row['drug_b_id']
            if u in valid_drugs and v in valid_drugs:
                # Ensure canonical ordering to avoid duplicates if graph is undirected
                u, v = min(u, v), max(u, v)
                pos_edges.append((u, v))
                self.adj_list[u].add(v)
                self.adj_list[v].add(u)
                self.degrees[u] += 1
                self.degrees[v] += 1
                
        pos_edges = list(set(pos_edges)) # Unique edges
        print(f"   -> Found {len(pos_edges)} valid positive DDI pairs.")
        
        # Degree-Matched Negative Sampling
        print("   -> Generating Degree-Matched Negative Samples...")
        # Group drugs by degree buckets to sample negatives of similar topological importance
        degree_buckets = defaultdict(list)
        for node, deg in self.degrees.items():
            # Bucket size of 10 for smoothing
            bucket = deg // 10
            degree_buckets[bucket].append(node)
            
        neg_edges = []
        for u, v in pos_edges:
            # We want to replace 'v' with a 'v_neg' that has a similar degree to 'v'
            target_bucket = self.degrees[v] // 10
            
            # Find a bucket that has elements (try adjacent buckets if empty)
            search_buckets = [target_bucket, target_bucket - 1, target_bucket + 1, target_bucket - 2, target_bucket + 2]
            v_neg = None
            for b in search_buckets:
                if b in degree_buckets and degree_buckets[b]:
                    # Randomly sample from this bucket until we find a non-neighbor
                    candidates = degree_buckets[b]
                    for _ in range(10): # Max retries
                        cand = random.choice(candidates)
                        if cand != u and cand not in self.adj_list[u]:
                            v_neg = cand
                            break
                    if v_neg is not None:
                        break
            
            # Fallback to random drug if degree-matching failed — bounded to prevent hang
            if v_neg is None:
                all_nodes      = list(valid_drugs)
                max_fallback   = len(all_nodes) * 3
                fallback_tries = 0
                while fallback_tries < max_fallback:
                    cand = random.choice(all_nodes)
                    if cand != u and cand not in self.adj_list[u]:
                        v_neg = cand
                        break
                    fallback_tries += 1

            if v_neg is None:
                # Truly exhausted — skip this positive rather than hang or duplicate
                continue

            neg_edges.append((u, v_neg))
            
        print(f"   -> Generated {len(neg_edges)} negative DDI pairs.")
        
        # Combine and label
        self.pairs = pos_edges + neg_edges
        self.labels = [1.0] * len(pos_edges) + [0.0] * len(neg_edges)
        
        # Shuffle
        combined = list(zip(self.pairs, self.labels))
        random.shuffle(combined)
        self.pairs, self.labels = zip(*combined)
        
        # Train/Val Split
        split_idx = int(len(self.pairs) * (1.0 - val_split))
        if mode == 'train':
            self.pairs = self.pairs[:split_idx]
            self.labels = self.labels[:split_idx]
        else:
            self.pairs = self.pairs[split_idx:]
            self.labels = self.labels[split_idx:]
            
        print(f"✅ Dataset ready: {len(self.pairs)} samples (Mode: {mode})")

    def __len__(self):
        return len(self.pairs)

    def _get_features(self, drug_id):
        x_g = self.genomic_dict[drug_id]
        x_p = self.pheno_dict.get(drug_id, self.zero_pheno)
        return torch.tensor(x_g, dtype=torch.float32), torch.tensor(x_p, dtype=torch.float32)

    def __getitem__(self, idx):
        u, v = self.pairs[idx]
        label = self.labels[idx]
        
        xg_u, xp_u = self._get_features(u)
        xg_v, xp_v = self._get_features(v)
        
        return xg_u, xp_u, xg_v, xp_v, torch.tensor(label, dtype=torch.float32)

def get_dataloaders(batch_size=256, val_split=0.1):
    train_dataset = DDIDataset(mode='train', val_split=val_split)
    val_dataset = DDIDataset(mode='val', val_split=val_split)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, train_dataset.genomic_dim, train_dataset.pheno_dim

if __name__ == "__main__":
    train_loader, val_loader, g_dim, p_dim = get_dataloaders(batch_size=32)
    for batch in train_loader:
        xg_u, xp_u, xg_v, xp_v, y = batch
        print(f"Batch shapes: xg_u={xg_u.shape}, xp_u={xp_u.shape}, y={y.shape}")
        break
