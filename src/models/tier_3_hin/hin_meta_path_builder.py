import pandas as pd
import numpy as np
import scipy.sparse as sp
from sqlalchemy import create_engine
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from src.config import settings

class HinMetaPathBuilder:
    """
    Constructs isolated Heterogeneous Information Network (HIN) Block Matrices.
    Phase 1: Genomic Meta-Path (D-P-P-D)
    Phase 2: Phenotypic Meta-Path (D-S-D)
    Projects transitions directly to Drug space (N_drugs x N_drugs) for memory optimization.
    """
    def __init__(self):
        self.engine = create_engine(settings.DB_URL)
        
    def build_genomic_meta_path(self):
        print("Sourcing Global Interactome (P-P)...")
        # 1. Pull the 11k node global P-P interactions
        df_pp = pd.read_sql("SELECT protein_a_uniprot, protein_b_uniprot FROM global_protein_interactions", self.engine)
        
        # 2. Prune Hub Proteins (degree > 500) to optimize computational costs and reduce noisy bridges
        pp_degrees = df_pp['protein_a_uniprot'].value_counts() + df_pp['protein_b_uniprot'].value_counts()
        hub_proteins = set(pp_degrees[pp_degrees > 500].index)
        if hub_proteins:
            print(f"Pruning {len(hub_proteins)} hub proteins with degree > 500.")
            df_pp = df_pp[~df_pp['protein_a_uniprot'].isin(hub_proteins) & ~df_pp['protein_b_uniprot'].isin(hub_proteins)]
            
        print("Sourcing Drug-Target Bipartite Map (D-P)...")
        # 3. Pull the Drug-Target map
        df_targets = pd.read_sql("""
            SELECT d.id as drug_id, dt.target_uniprot_id, dt.affinity_value
            FROM drugs d 
            JOIN drug_targets dt ON d.id = dt.drug_id
            WHERE dt.target_uniprot_id IS NOT NULL
        """, self.engine)
        
        # We only keep targets that explicitly exist within the massive P-P interactome to prevent isolated bridges.
        valid_proteins = set(df_pp['protein_a_uniprot']).union(set(df_pp['protein_b_uniprot']))
        df_targets = df_targets[df_targets['target_uniprot_id'].isin(valid_proteins)]
        
        # 4. Create the Index Mappers
        unique_drugs = sorted(df_targets['drug_id'].unique())
        unique_proteins = sorted(valid_proteins)
        
        num_drugs = len(unique_drugs)
        num_proteins = len(unique_proteins)
        
        drug_idx = {d_id: i for i, d_id in enumerate(unique_drugs)}
        prot_idx = {p_id: i for i, p_id in enumerate(unique_proteins)}
        
        # 5. Construct W_PP (Protein-Protein CSR Matrix)
        rows_p = [prot_idx[p] for p in df_pp['protein_a_uniprot']]
        cols_p = [prot_idx[p] for p in df_pp['protein_b_uniprot']]
        
        W_PP = sp.csr_matrix((np.ones(len(rows_p)), (rows_p, cols_p)), shape=(num_proteins, num_proteins))
        W_PP = W_PP.maximum(W_PP.T)
        
        # Row-normalize W_PP
        row_sums_pp = np.array(W_PP.sum(axis=1)).flatten()
        row_sums_pp[row_sums_pp == 0] = 1.0
        W_PP_norm = sp.diags(1.0 / row_sums_pp) * W_PP
        
        # 6. Construct W_DP (Drug-Protein CSR Matrix) using affinity weights if available
        df_targets['weight'] = df_targets['affinity_value'].fillna(5.0)
        
        rows_d = [drug_idx[d] for d in df_targets['drug_id']]
        cols_dp = [prot_idx[p] for p in df_targets['target_uniprot_id']]
        weights_dp = df_targets['weight'].values
        
        W_DP = sp.csr_matrix((weights_dp, (rows_d, cols_dp)), shape=(num_drugs, num_proteins))
        
        # Row-normalize W_DP (Drug -> Target transition)
        row_sums_dp = np.array(W_DP.sum(axis=1)).flatten()
        row_sums_dp[row_sums_dp == 0] = 1.0
        W_DP_norm = sp.diags(1.0 / row_sums_dp) * W_DP
        
        # Column-normalize W_DP to get W_PD (Target -> Drug transition)
        col_sums_dp = np.array(W_DP.sum(axis=0)).flatten()
        col_sums_dp[col_sums_dp == 0] = 1.0
        W_PD_norm = sp.diags(1.0 / col_sums_dp) * W_DP.T
        
        # 7. Project 3-hop Genomic Meta-path to Drug space (D-P-P-D)
        print("Projecting 3-hop D-P-P-D Genomic Meta-Path...")
        M_DPPD = W_DP_norm.dot(W_PP_norm).dot(W_PD_norm)
        
        # Apply sparseness threshold to prune low-weight noisy connections
        M_DPPD = M_DPPD.tolil()
        M_DPPD.setdiag(0.0) # Avoid self-loop bias
        M_DPPD = M_DPPD.tocsr()
        
        M_DPPD.data[M_DPPD.data < 0.01] = 0.0
        M_DPPD.eliminate_zeros()
        
        # Row-normalize to build a stable transition matrix
        row_sums_m = np.array(M_DPPD.sum(axis=1)).flatten()
        row_sums_m[row_sums_m == 0] = 1.0
        M_DPPD_norm = sp.diags(1.0 / row_sums_m) * M_DPPD
        
        print(f"Genomic Meta-Path successfully built: {M_DPPD_norm.shape[0]}x{M_DPPD_norm.shape[1]} Geometry mapping {num_drugs} Drugs.")
        return M_DPPD_norm, unique_drugs, unique_proteins

    def build_phenotypic_meta_path(self):
        import gzip
        
        print("Sourcing Drug IDs for Phenotypic matching...")
        drugs = pd.read_sql("SELECT id, pubchem_cid FROM drugs WHERE pubchem_cid IS NOT NULL", self.engine)
        
        # SIDER maps PubChem CIDs via CID1 + 8 digits
        drugs['stitch_id'] = drugs['pubchem_cid'].apply(lambda x: f"CID1{int(x):08d}")
        stitch_to_id = dict(zip(drugs['stitch_id'], drugs['id']))
        
        from src.config import PROJECT_ROOT
        sider_path = os.path.join(PROJECT_ROOT, "data", "raw", "meddra_all_se.tsv.gz")
        
        print("Extracting Bipartite Edges (D-S) from SIDER MedDRA Database...")
        se_data = []
        with gzip.open(sider_path, 'rt') as f:
            for line in f:
                parts = line.strip().split('\t')
                stitch_id = parts[0]
                side_effect = parts[5] # MedDRA Term
                
                if stitch_id in stitch_to_id:
                    se_data.append({
                        'drug_id': stitch_to_id[stitch_id],
                        'side_effect': side_effect
                    })
        
        df_se = pd.DataFrame(se_data).drop_duplicates()
        
        # 3. Create Index Mappers
        unique_drugs = sorted(df_se['drug_id'].unique())
        unique_side_effects = sorted(df_se['side_effect'].unique())
        
        num_drugs = len(unique_drugs)
        num_se = len(unique_side_effects)
        
        drug_idx = {d_id: i for i, d_id in enumerate(unique_drugs)}
        se_idx = {se_id: i for i, se_id in enumerate(unique_side_effects)}
        
        # 4. Calculate IDF weights to suppress high-frequency clinical hubs (e.g., headache, nausea)
        print("Calculating IDF weights for side effects...")
        se_counts = df_se['side_effect'].value_counts()
        idf_weights = {se_id: np.log(1.0 + num_drugs / count) for se_id, count in se_counts.items()}
        
        # 5. Construct W_DS (Drug-SideEffect CSR Matrix) with IDF weights
        rows_d = [drug_idx[d] for d in df_se['drug_id']]
        cols_s = [se_idx[s] for s in df_se['side_effect']]
        weights_ds = [idf_weights[s] for s in df_se['side_effect']]
        
        W_DS = sp.csr_matrix((weights_ds, (rows_d, cols_s)), shape=(num_drugs, num_se))
        
        # Row-normalize W_DS (Drug -> SideEffect transition)
        row_sums_ds = np.array(W_DS.sum(axis=1)).flatten()
        row_sums_ds[row_sums_ds == 0] = 1.0
        W_DS_norm = sp.diags(1.0 / row_sums_ds) * W_DS
        
        # Column-normalize W_DS to get W_SD (SideEffect -> Drug transition)
        col_sums_ds = np.array(W_DS.sum(axis=0)).flatten()
        col_sums_ds[col_sums_ds == 0] = 1.0
        W_SD_norm = sp.diags(1.0 / col_sums_ds) * W_DS.T
        
        # 6. Project 2-hop Phenotypic Meta-path (D-S-D)
        print("Projecting 2-hop D-S-D Phenotypic Meta-Path...")
        M_DSD = W_DS_norm.dot(W_SD_norm)
        
        # Apply sparseness threshold to prune low-weight noisy connections
        M_DSD = M_DSD.tolil()
        M_DSD.setdiag(0.0) # Avoid self-loop bias
        M_DSD = M_DSD.tocsr()
        
        M_DSD.data[M_DSD.data < 0.01] = 0.0
        M_DSD.eliminate_zeros()
        
        # Row-normalize to build a stable transition matrix
        row_sums_m = np.array(M_DSD.sum(axis=1)).flatten()
        row_sums_m[row_sums_m == 0] = 1.0
        M_DSD_norm = sp.diags(1.0 / row_sums_m) * M_DSD
        
        print(f"Phenotypic Meta-Path successfully built: {M_DSD_norm.shape[0]}x{M_DSD_norm.shape[1]}")
        return M_DSD_norm, unique_drugs, unique_side_effects
