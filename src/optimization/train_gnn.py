import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
import numpy as np

# Ensure local imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings
from src.data.pyg_dataset import build_hetero_data
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_positive_pairs, load_all_drugs, sample_negative_pairs
from src.evaluation.metrics import calculate_ddi_metrics

# --- LAPTOP OPTIMIZATIONS ---
# 1. Force CPU to avoid VRAM explosion
DEVICE = torch.device('cpu') 
# 2. Small batch size to prevent RAM spikes during backprop
BATCH_SIZE = 128
# 3. Epochs constrained for quick demonstration
EPOCHS = 10

def prepare_training_data(db_engine):
    print("📦 Loading Ground Truth from PostgreSQL...")
    positive_df = load_positive_pairs(db_engine)
    all_drugs_df = load_all_drugs(db_engine)
    
    # Generate an equal number of negative pairs for balanced training (1:1 Ratio)
    negative_df = sample_negative_pairs(positive_df, all_drugs_df, seed=42)
    # We restrict negative sampling to 1:1 for training speed. 
    # (Evaluation used 1:10, but training needs balanced gradients)
    negative_df = negative_df.sample(n=len(positive_df), random_state=42) 
    
    import pandas as pd
    dataset_df = pd.concat([positive_df, negative_df], ignore_index=True)
    
    # Shuffle
    dataset_df = dataset_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    return dataset_df

def extract_tensor_batch(batch_indices, data, all_drugs):
    """
    Given pair indices, map back to the actual matrix row indices and extract tensors.
    """
    drug_to_idx = {drug_id: idx for idx, drug_id in enumerate(all_drugs['id'].values)}
    
    idx_i = [drug_to_idx[id1] for id1 in batch_indices[:, 0]]
    idx_j = [drug_to_idx[id2] for id2 in batch_indices[:, 1]]
    
    x_gen_i = data['drug'].x_genomic[idx_i]
    x_pheno_i = data['drug'].x_pheno[idx_i]
    
    x_gen_j = data['drug'].x_genomic[idx_j]
    x_pheno_j = data['drug'].x_pheno[idx_j]
    
    return x_gen_i, x_pheno_i, x_gen_j, x_pheno_j

def train():
    print("="*60)
    print("🚀 INITIATING LAPTOP-OPTIMIZED GNN TRAINING (HAN)")
    print("="*60)
    
    # 1. Load the massive topological footprint
    data = build_hetero_data()
    data = data.to(DEVICE)
    
    db_engine = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    dataset_df = prepare_training_data(db_engine)
    
    # Fix reproducibility: set PyTorch seed alongside numpy
    torch.manual_seed(42)

    # 2. Train / Test Split (80% Train, 20% validation)
    pairs = dataset_df[['id1', 'id2']].values
    labels = dataset_df['label'].values.astype(np.float32)
    
    train_pairs, test_pairs, train_labels, test_labels = train_test_split(
        pairs, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"🧬 Training Pairs: {len(train_pairs)} | Testing Pairs: {len(test_pairs)}")
    
    # 3. Model Architecture
    model = DrugSafetyHAN(genomic_dim=data.genomic_dims, pheno_dim=data.pheno_dims, hidden_dim=32).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    # BCEWithLogitsLoss: numerically stable, expects raw logits (no sigmoid in model)
    criterion = nn.BCEWithLogitsLoss()

    # 4. Training Loop
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for start in range(0, len(train_pairs), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(train_pairs))
            batch_pairs  = train_pairs[start:end]
            batch_labels = torch.tensor(train_labels[start:end], dtype=torch.float32).to(DEVICE)

            x_gi, x_pi, x_gj, x_pj = extract_tensor_batch(batch_pairs, data, all_drugs_df)

            optimizer.zero_grad()
            logits = model(x_gi.to(DEVICE), x_pi.to(DEVICE), x_gj.to(DEVICE), x_pj.to(DEVICE))
            loss   = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        print(f"🔄 Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss / max(1, len(train_pairs) // BATCH_SIZE):.4f}")

    # 5. Validation Loop
    print("\n🔬 Compiling Final AUROC Validation Scores...")
    model.eval()
    all_preds = []
    with torch.no_grad():
        for start in range(0, len(test_pairs), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(test_pairs))
            batch_pairs = test_pairs[start:end]

            x_gi, x_pi, x_gj, x_pj = extract_tensor_batch(batch_pairs, data, all_drugs_df)
            logits = model(x_gi.to(DEVICE), x_pi.to(DEVICE), x_gj.to(DEVICE), x_pj.to(DEVICE))
            # Apply sigmoid to convert logits → probabilities for metrics
            preds = torch.sigmoid(logits)

            if preds.dim() == 0:
                all_preds.append(preds.unsqueeze(0))
            else:
                all_preds.append(preds)
    
    final_predictions = torch.cat(all_preds).cpu().numpy()
    metrics = calculate_ddi_metrics(test_labels, final_predictions, ef_fraction=0.01)
    
    print("\n🏆 PYTORCH GNN (HAN) BENCHMARK 🏆")
    print(f"AUROC: {metrics['AUROC']:.4f}")
    print(f"AUPR:  {metrics['AUPR']:.4f}")
    print(f"EF@1%: {metrics['EF@1%']:.2f}")

if __name__ == "__main__":
    train()
