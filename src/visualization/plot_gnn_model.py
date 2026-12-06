import sys
import os
import pandas as pd
import numpy as np
import networkx as nx
try:
    import torch
except ImportError:
    print("❌ Error: PyTorch is required to visualize the GNN models. Please install it via 'pip install torch'")
    sys.exit(1)
from pyvis.network import Network
from sqlalchemy import create_engine

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)

from src.config import settings
from src.data.pyg_dataset import build_hetero_data
from src.models.tier_4_gnn.han_classifier import DrugSafetyHAN
from src.evaluation.evaluate_ablation import load_all_drugs

def generate_gnn_visualization():
    print("🚀 Initializing GNN (Tier 4 HAN) Visualization...")
    engine = create_engine(settings.DB_URL)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        data = build_hetero_data()
        all_drugs_df = load_all_drugs(engine)
        drug_to_idx = {did: i for i, did in enumerate(all_drugs_df['id'].values)}
        
        hidden_dim = 64
        model = DrugSafetyHAN(data.genomic_dims, data.pheno_dims, hidden_dim).to(device)
        checkpoint_path = os.path.join(project_root, "data/checkpoints/han_best.pt")
        
        if not os.path.exists(checkpoint_path):
            print(f"❌ Error: Model checkpoint not found at {checkpoint_path}")
            print("   Please run 'python src/optimization/train_gnn_full.py' first.")
            return

        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        print("🧠 Loaded DrugSafetyHAN Best Weights successfully!")
    except Exception as e:
        print(f"❌ Error loading GNN components: {e}")
        return

    # 1. Fetch a small cluster of known interactions
    print("📥 Fetching a sample cluster of interacting drugs...")
    interactions = pd.read_sql("""
        SELECT di.drug_a_id as id1, d1.generic_name as name1,
               di.drug_b_id as id2, d2.generic_name as name2
        FROM drug_interactions di
        JOIN drugs d1 ON di.drug_a_id = d1.id
        JOIN drugs d2 ON di.drug_b_id = d2.id
        WHERE d1.smiles IS NOT NULL AND d2.smiles IS NOT NULL
        LIMIT 15
    """, engine)

    unique_drugs = {}
    for _, row in interactions.iterrows():
        unique_drugs[row['id1']] = row['name1']
        unique_drugs[row['id2']] = row['name2']

    drug_ids = list(unique_drugs.keys())
    print(f"🧬 Analyzing {len(drug_ids)} unique drugs...")

    # 3. Build the Graph
    G = nx.Graph()

    for d_id, name in unique_drugs.items():
        G.add_node(d_id, label=name, title=f"ID: {d_id}", color="#FFD700", size=30) # Gold nodes for GNN

    # Ground Truth Interactions
    for _, row in interactions.iterrows():
        G.add_edge(row['id1'], row['id2'], color="red", weight=4, title="Known Interaction", dashes=False)

    print("🧪 Calculating GNN Interaction Probabilities...")
    
    with torch.no_grad():
        for i in range(len(drug_ids)):
            for j in range(i + 1, len(drug_ids)):
                id1, id2 = drug_ids[i], drug_ids[j]

                idx1, idx2 = drug_to_idx.get(id1), drug_to_idx.get(id2)
                if idx1 is None or idx2 is None:
                    continue
                
                xgi = data['drug'].x_genomic[[idx1]].to(device)
                xpi = data['drug'].x_pheno[[idx1]].to(device)
                xgj = data['drug'].x_genomic[[idx2]].to(device)
                xpj = data['drug'].x_pheno[[idx2]].to(device)
                
                prob = model(xgi, xpi, xgj, xpj).item()

                if prob > 0.5:
                    # GNN Prediction Edge
                    if not G.has_edge(id1, id2):
                         G.add_edge(id1, id2, color="#AA00FF", weight=max(1, int(prob*5)), title=f"HAN Risk Prob: {prob:.4f}", dashes=True)

    # 4. Generate Interactive HTML with Pyvis
    print("🎨 Rendering interactive HTML graph...")
    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white")
    net.from_nx(G)
    
    net.repulsion(node_distance=250, central_gravity=0.1, spring_length=200, spring_strength=0.05, damping=0.09)
    
    output_file = "gnn_model_network.html"
    net.write_html(output_file)
    print(f"✅ Success! Open '{output_file}' in your web browser to view the HAN graph.")

if __name__ == "__main__":
    generate_gnn_visualization()
