import pandas as pd
import numpy as np
import networkx as nx
from sqlalchemy import create_engine
from scipy.sparse import csr_matrix, diags

from src.models.tier_2_network.rwr import RWR

class PPIGraphBuilder:
    """
    Offline builder for the Protein-Protein Interaction graph.
    Responsible for fetching edges from the database, creating the graph,
    and generating the column-normalized transition matrix.
    """
    def __init__(self, db_url):
        self.engine = create_engine(db_url)
        print("Building Protein-Protein Interaction (PPI) Network from Database...")
        self._build_network()

    def _build_network(self):
        # 1. Fetch protein edges using the correct schema columns
        ppi_data = pd.read_sql("SELECT protein_a_uniprot, protein_b_uniprot FROM protein_interactions", self.engine)
        
        # 2. Build graph to get nodes and adjacency matrix
        G = nx.Graph()
        edges = list(zip(ppi_data['protein_a_uniprot'], ppi_data['protein_b_uniprot']))
        G.add_edges_from(edges)
        
        # 3. Create index mappings for the matrix
        self.nodes = list(G.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        self.num_nodes = len(self.nodes)
        
        # 4. Build Transition Matrix using the RWR core math
        adj_matrix = nx.to_scipy_sparse_array(G, nodelist=self.nodes)
        self.transition_matrix = RWR.build_transition_matrix(adj_matrix)
        
        # 5. Pre-load drug targets to create seed vectors (with affinity values)
        self.drug_targets = pd.read_sql("SELECT drug_id, target_uniprot_id, affinity_value FROM drug_targets", self.engine)
        
        print(f"PPI Network built with {self.num_nodes} proteins and {len(edges)} interactions.")

    def get_drug_seed_vector(self, drug_id):
        """Creates the initial probability vector (p0) for a drug, weighted by affinity values."""
        df_drug = self.drug_targets[self.drug_targets['drug_id'] == drug_id]
        
        p0 = np.zeros(self.num_nodes)
        valid_targets = 0
        
        for _, row in df_drug.iterrows():
            target = row['target_uniprot_id']
            affinity = row['affinity_value']
            
            if target in self.node_to_idx:
                idx = self.node_to_idx[target]
                # Default to 5.0 (median affinity) if missing
                weight = float(affinity) if affinity is not None and not np.isnan(affinity) else 5.0
                p0[idx] = weight
                valid_targets += 1
                
        # Normalize the seed vector to form a valid probability distribution
        sum_p0 = np.sum(p0)
        if sum_p0 > 0:
            p0 = p0 / sum_p0
            
        return p0, valid_targets
