import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import sys
import numpy as np

# Ensure local imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.data.train_dataset import get_dataloaders
from src.evaluation.metrics import calculate_ddi_metrics
from src.config import settings

PATIENCE = 20   # early-stopping patience (epochs without AUPR improvement)


def train_gnn(epochs=10, batch_size=256, lr=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("🚀 Initializing GNN Training Protocol...")

    # 1. Load Data
    train_loader, val_loader, g_dim, p_dim = get_dataloaders(batch_size=batch_size)

    # 2. Setup Device (CPU or GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using Compute Device: {device}")

    # 3. Initialize Model
    model = DrugSafetyHAN(genomic_dim=g_dim, pheno_dim=p_dim, hidden_dim=64).to(device)

    # 4. Optimizer and Loss — BCEWithLogitsLoss is numerically stable (no sigmoid in model)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_val_aupr    = -1.0
    patience_counter = 0
    save_path  = os.path.join(os.path.dirname(settings.NETWORK_FEATURES), 'models')
    os.makedirs(save_path, exist_ok=True)
    model_path = os.path.join(save_path, 'drug_safety_han.pth')

    print(f"🏃 Starting Training Loop for {epochs} Epochs (patience={PATIENCE})...")

    # 5. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss  = 0.0
        train_total = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for xg_u, xp_u, xg_v, xp_v, labels in progress_bar:
            xg_u, xp_u = xg_u.to(device), xp_u.to(device)
            xg_v, xp_v = xg_v.to(device), xp_v.to(device)
            labels      = labels.to(device)

            optimizer.zero_grad()
            logits = model(xg_u, xp_u, xg_v, xp_v)
            loss   = criterion(logits, labels)
            loss.backward()
            # Gradient clipping — prevents NaN from attention logit overflow
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss  += loss.item() * labels.size(0)
            train_total += labels.size(0)
            progress_bar.set_postfix({'loss': loss.item()})

        epoch_train_loss = train_loss / train_total

        # 6. Validation — collect all predictions, compute AUPR
        model.eval()
        val_logits_list = []
        val_labels_list = []

        with torch.no_grad():
            for xg_u, xp_u, xg_v, xp_v, labels in val_loader:
                xg_u, xp_u = xg_u.to(device), xp_u.to(device)
                xg_v, xp_v = xg_v.to(device), xp_v.to(device)
                logits = model(xg_u, xp_u, xg_v, xp_v)
                val_logits_list.append(torch.sigmoid(logits).cpu())
                val_labels_list.append(labels)

        val_probs  = torch.cat(val_logits_list).numpy()
        val_true   = torch.cat(val_labels_list).numpy()
        val_metrics = calculate_ddi_metrics(val_true, val_probs)
        epoch_val_aupr = val_metrics['AUPR']

        # Print attention balance
        with torch.no_grad():
            attn = torch.softmax(model.meta_attention.mean(dim=1), dim=0)
            print(f"📊 Epoch {epoch} | Train Loss: {epoch_train_loss:.4f} | "
                  f"Val AUPR: {epoch_val_aupr:.4f} AUROC: {val_metrics['AUROC']:.4f}")
            print(f"   -> Avg Meta-Attention | Genomic: {attn[0]:.3f} | Phenotypic: {attn[1]:.3f}")

        # 7. Early stopping on AUPR (not loss)
        if epoch_val_aupr > best_val_aupr:
            best_val_aupr    = epoch_val_aupr
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
            print(f"   -> 💾 Saved (Best Val AUPR: {best_val_aupr:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"   -> Early stopping triggered at epoch {epoch} (no AUPR improvement for {PATIENCE} epochs)")
                break

    print("✅ Training Complete!")

if __name__ == "__main__":
    train_gnn(epochs=5, batch_size=256)
