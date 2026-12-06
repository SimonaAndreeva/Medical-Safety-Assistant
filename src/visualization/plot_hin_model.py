import pandas as pd
import numpy as np
import networkx as nx
from pyvis.network import Network
from sqlalchemy import create_engine
import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)

# Import Tier 3 Models
from src.config import settings
from src.models.tier_3_hin.hin_network_model import HINGenomicNetworkModel
from src.models.tier_3_hin.hin_pheno_network_model import HINPhenotypicNetworkModel

def generate_hin_visualization():
    print("🚀 Initializing HIN (Tier 3) Visualization...")
    engine = create_engine(settings.DB_URL)
    
    print("⏳ Loading HIN Models (Genomic and Phenotypic Meta-Paths)...")
    genomic_model = HINGenomicNetworkModel()
    phenotypic_model = HINPhenotypicNetworkModel()

    # 1. Fetch a small cluster of known interactions
    print("📥 Fetching a sample cluster of interacting drugs...")
    interactions = pd.read_sql("""
        SELECT di.drug_a_id as id1, d1.smiles as smiles1, d1.generic_name as name1,
               di.drug_b_id as id2, d2.smiles as smiles2, d2.generic_name as name2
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
        G.add_node(d_id, label=name, title=f"ID: {d_id}", color="#97C2FC", size=30)

    # Ground Truth Interactions
    for _, row in interactions.iterrows():
        G.add_edge(row['id1'], row['id2'], color="red", weight=3, title="Known Interaction", dashes=False)

    print("🧪 Calculating HIN Meta-Path Scores...")
    # Pre-calculate to avoid loop overhead
    for i in range(len(drug_ids)):
        for j in range(i + 1, len(drug_ids)):
            id1, id2 = drug_ids[i], drug_ids[j]

            # Vectorized inference works best, but for visualizer simple passing is ok
            g_sim = genomic_model.get_network_similarity([id1], [id2])[0][0]
            p_sim = phenotypic_model.get_network_similarity([id1], [id2])[0][0]

            if g_sim > 0.05:
                # Add genomic similarity
                if not G.has_edge(id1, id2):
                     G.add_edge(id1, id2, color="blue", weight=max(1, int(g_sim*100)), title=f"HIN Gen: {g_sim:.4f}", dashes=True)

            if p_sim > 0.05:
                # Add phenotypic similarity
                if not G.has_edge(id1, id2):
                     G.add_edge(id1, id2, color="green", weight=max(1, int(p_sim*100)), title=f"HIN Pheno: {p_sim:.4f}", dashes=[5, 5])

    # 4. Generate Interactive HTML with Pyvis
    print("🎨 Rendering interactive HTML graph...")
    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white")
    net.from_nx(G)
    
    net.repulsion(node_distance=200, central_gravity=0.1, spring_length=200, spring_strength=0.05, damping=0.09)
    
    output_file = "hin_model_network.html"
    net.write_html(output_file)
    print(f"✅ Success! Open '{output_file}' in your web browser to view the HIN graph.")

if __name__ == "__main__":
    generate_hin_visualization()
