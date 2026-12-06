import pandas as pd
import numpy as np
import networkx as nx
from sqlalchemy import create_engine
from scipy.sparse import csr_matrix, diags

from src.models.tier_2_network.rwr import RWR

class GlobalPPIGraphBuilder:
    """
    Offline builder for the massive, isolated GLOBAL human interactome.
    Builds a 20,000-node graph and executes Degree-Penalization logic to stop
    the RWR walker from becoming uniformly trapped in Massive Hub Proteins (like p53).
    """
    def __init__(self, db_url):
        self.engine = create_engine(db_url)
        print("🌍 Building GLOBAL Protein-Protein Interaction Network from Database...")
        self._build_network()

    def _build_network(self):
        # 1. Fetch from the isolated global dataset
        ppi_data = pd.read_sql("SELECT protein_a_uniprot, protein_b_uniprot FROM global_protein_interactions", self.engine)
        
        # 2. Build graph natively
        G = nx.Graph()
        edges = list(zip(ppi_data['protein_a_uniprot'], ppi_data['protein_b_uniprot']))
        G.add_edges_from(edges)
        
        self.nodes = list(G.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        self.num_nodes = len(self.nodes)
        
        # 3. Adjacency Matrix
        adj_matrix = nx.to_scipy_sparse_array(G, nodelist=self.nodes)
        
        # 4. Degree Penalization Logic for the Global Hubs
        # alpha=1.2 penalizes hub proteins (e.g. p53 with degree >1000) more than standard
        # normalization (alpha=1.0), preventing the RWR walker from collapsing to hubs.
        # transition_ij = W_ij / degree(j)^alpha
        degrees = np.array(adj_matrix.sum(axis=0)).flatten()
        degrees[degrees == 0] = 1.0  # isolated nodes treated as self-loops

        inv_degree_penalized = np.power(degrees, -1.2)   # alpha=1.2 hub penalty (was 1.0)
        degree_matrix        = diags(inv_degree_penalized)

        self.transition_matrix = adj_matrix.dot(degree_matrix)

        # 5. Pre-load valid cross-mapped drug targets (include affinity for weighted seeding)
        self.drug_targets = pd.read_sql(
            "SELECT drug_id, target_uniprot_id, affinity_value FROM drug_targets",
            self.engine,
        )
        
        print(f"✅ Global PPI Network built with {self.num_nodes:,} proteins and {len(edges):,} verified physical interactions.")

    def get_drug_seed_vector(self, drug_id):
        """Build an affinity-weighted seed vector, matching local PPIGraphBuilder behaviour."""
        targets_df    = self.drug_targets[self.drug_targets['drug_id'] == drug_id]
        p0            = np.zeros(self.num_nodes)
        valid_targets = 0

        for _, row in targets_df.iterrows():
            target = row['target_uniprot_id']
            if target in self.node_to_idx:
                idx    = self.node_to_idx[target]
                weight = float(row['affinity_value']) if pd.notna(row['affinity_value']) else 5.0
                p0[idx] = weight
                valid_targets += 1

        if valid_targets > 0:
            p0 = p0 / p0.sum()   # normalize to probability distribution

        return p0, valid_targets
