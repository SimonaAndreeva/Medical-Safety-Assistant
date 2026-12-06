import sys
import os

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)

import pandas as pd
import networkx as nx
from pyvis.network import Network
from sqlalchemy import create_engine, text
from src.config import settings

def draw_small_weighted_map(limit=100):
    print(f"🌍 Generating Small Weighted PPI Map (Limit: {limit} edges)...")
    
    engine = create_engine(settings.DB_URL)
    
    with engine.connect() as conn:
        # Get a smaller slice of the network with weights
        query_ppi = text(f"""
            SELECT protein_a_uniprot, protein_b_uniprot, consensus_score 
            FROM protein_interactions 
            LIMIT {limit}
        """)
        df_ppi = pd.read_sql_query(query_ppi, conn)
        print(f"   -> Loaded {len(df_ppi)} interactions.")

        # Get unique uniprot IDs
        unique_proteins = set(df_ppi['protein_a_uniprot']).union(set(df_ppi['protein_b_uniprot']))
        if not unique_proteins:
            print("No proteins found.")
            return

        # Query drug_targets to find readable names for these Uniprot IDs
        formatted_uniprots = tuple(unique_proteins)
        if len(formatted_uniprots) == 1:
            formatted_uniprots = f"('{formatted_uniprots[0]}')"

        query_names = text(f"""
            SELECT target_uniprot_id, target_name
            FROM drug_targets
            WHERE target_uniprot_id IN {formatted_uniprots}
        """)
        df_names = pd.read_sql_query(query_names, conn)
        
        # Create a dictionary mapping Uniprot ID to readable name
        # If there are duplicates, we'll take the first one
        name_map = {}
        for _, row in df_names.iterrows():
            if row['target_uniprot_id'] not in name_map:
                name_map[row['target_uniprot_id']] = row['target_name']

    # Build Graph
    G = nx.Graph()
    
    for _, row in df_ppi.iterrows():
        p1 = row['protein_a_uniprot']
        p2 = row['protein_b_uniprot']
        weight = row['consensus_score']
        
        # Get readable names or fallback to Uniprot ID
        n1 = name_map.get(p1, p1)
        n2 = name_map.get(p2, p2)
        
        G.add_node(p1, label=n1, title=f"Uniprot: {p1}", color="#ff7b00", size=15)
        G.add_node(p2, label=n2, title=f"Uniprot: {p2}", color="#ff7b00", size=15)
        
        # Add edge with weight as label and width proportional to weight
        edge_width = max(1, weight * 5) # Scale the weight for visual thickness
        G.add_edge(p1, p2, color="#777777", width=edge_width, label=str(weight), title=f"Score: {weight}")

    print(f"   -> Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    # Visualize
    net = Network(height="900px", width="100%", bgcolor="#ffffff", font_color="black", notebook=False)
    
    # Configure physics for a small graph
    net.barnes_hut(gravity=-5000, central_gravity=0.3, spring_length=150, spring_strength=0.05, damping=0.09)
    
    net.from_nx(G)
    
    # Enable edge labels to be visible
    net.set_options("""
    var options = {
      "edges": {
        "color": {
          "inherit": true
        },
        "smooth": false,
        "font": {
          "size": 12,
          "align": "middle"
        }
      },
      "nodes": {
        "font": {
          "size": 16
        }
      },
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -5000,
          "springLength": 150,
          "springConstant": 0.05
        },
        "minVelocity": 0.75
      }
    }
    """)
    
    output_file = "small_weighted_network.html"
    net.show(output_file, notebook=False)
    print(f"✅ Map saved to: {output_file}")
    
    # Make it standalone
    js_path = os.path.join(current_dir, '..', '..', 'lib', 'bindings', 'utils.js')
    if os.path.exists(js_path):
        with open(output_file, 'r', encoding='utf-8') as f:
            html = f.read()
        with open(js_path, 'r', encoding='utf-8') as f:
            js = f.read()
        html = html.replace('<script src="lib/bindings/utils.js"></script>', f'<script>\\n{js}\\n</script>')
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html)
        print("✅ Standalone HTML created.")

if __name__ == "__main__":
    draw_small_weighted_map(limit=50)
