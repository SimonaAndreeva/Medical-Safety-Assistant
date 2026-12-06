import os
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from rdkit import Chem
from rdkit.Chem import AllChem
import sys

# --- PATHS & CONFIG ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import settings
from src.models.tier_1_similarity.binary_similarity import TanimotoEngine, JaccardEngine
from src.models.tier_1_similarity.chemical_sim import SimilarityEngine
PROCESSED_DATA_DIR = "data/processed/"
PHENO_MATRIX_PATH = os.path.join(PROCESSED_DATA_DIR, "phenotypic_matrix.pkl")

class AdvancedFusionModel:
    def __init__(self):
        # Load the side-effect matrix we just built
        with open(PHENO_MATRIX_PATH, 'rb') as f:
            df_pheno = pickle.load(f) # Rows=DrugIDs, Cols=SideEffects
        
        # Run ATC-guided phenotypic imputation to fill missing drugs
        try:
            from sqlalchemy import create_engine
            engine = create_engine(settings.DB_URL)
            
            # Fetch all drugs in database
            drugs_df = pd.read_sql("SELECT id FROM drugs", engine)
            all_db_ids = set(drugs_df['id'])
            
            missing_ids = all_db_ids - set(df_pheno.index)
            
            if missing_ids:
                print(f"   -> Imputing SIDER phenotypic vectors for {len(missing_ids)} missing drugs...")
                df_atc = pd.read_sql("SELECT drug_id, atc_code FROM drug_atc_codes", engine)
                
                # Group by prefix levels
                atc_levels = {5: {}, 4: {}, 3: {}}
                for _, row in df_atc.iterrows():
                    d_id = row['drug_id']
                    code = row['atc_code']
                    if not code: continue
                    for level in atc_levels.keys():
                        prefix = code[:level]
                        if len(prefix) == level:
                            if prefix not in atc_levels[level]:
                                atc_levels[level][prefix] = []
                            atc_levels[level][prefix].append(d_id)
                            
                drug_to_atc = df_atc.groupby('drug_id')['atc_code'].apply(list).to_dict()
                
                imputed_rows = {}
                for m_id in missing_ids:
                    atc_codes = drug_to_atc.get(m_id, [])
                    imputed_vector = None
                    for level in [5, 4, 3]:
                        cohort = []
                        for code in atc_codes:
                            prefix = code[:level]
                            if len(prefix) == level and prefix in atc_levels[level]:
                                cohort.extend(atc_levels[level][prefix])
                        cohort = list(set(cohort))
                        valid_cohort = [c for c in cohort if c in df_pheno.index]
                        if valid_cohort:
                            imputed_vector = df_pheno.loc[valid_cohort].mean(axis=0).values
                            break
                    if imputed_vector is not None:
                        imputed_rows[m_id] = imputed_vector
                        
                if imputed_rows:
                    df_imputed = pd.DataFrame.from_dict(imputed_rows, orient='index', columns=df_pheno.columns)
                    df_pheno = pd.concat([df_pheno, df_imputed])
                    print(f"   -> Successfully imputed {len(imputed_rows)} phenotypic vectors.")
        except Exception as e:
            print(f"⚠️  Phenotypic imputation during AdvancedFusion initialization failed: {e}")

        # O(1) Hash Map for row lookup
        self.known_pheno_ids = set(df_pheno.index)
        self.pheno_idx_map = {drug_id: idx for idx, drug_id in enumerate(df_pheno.index)}
        
        # Convert heavy Pandas DataFrame to fast Sparse CSR Matrix
        self.pheno_matrix_sparse = csr_matrix(df_pheno.values)
        
        self._fp_cache = {}  # Upgrade 2: Fingerprint Cache
        print(f"Fusion Model Initialized with {len(self.known_pheno_ids)} phenotypic drug profiles (Sparse Vectorized).")

    _FP_CACHE_MAX = 10_000   # bound memory usage in long-running services

    def _get_fingerprint(self, smiles):
        """Compute and cache Morgan fingerprints as flat numpy bit arrays."""
        import warnings

        if not smiles or not isinstance(smiles, str):
            return np.zeros(2048, dtype=int)

        if smiles in self._fp_cache:
            return self._fp_cache[smiles]

        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            warnings.warn(
                f"Invalid SMILES (first 60 chars): '{smiles[:60]}'. "
                "Returning zero fingerprint — this pair's chemical similarity will be 0.",
                UserWarning,
                stacklevel=3,
            )
            fp_arr = np.zeros(2048, dtype=int)
            if len(self._fp_cache) < self._FP_CACHE_MAX:
                self._fp_cache[smiles] = fp_arr
            return fp_arr

        morgan_generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
        fp_arr = morgan_generator.GetFingerprintAsNumPy(mol)

        if len(self._fp_cache) < self._FP_CACHE_MAX:
            self._fp_cache[smiles] = fp_arr
        return fp_arr

    def get_chemical_similarity(self, query_smiles_list, database_smiles_list):
        """Vectorized Tanimoto similarity for 2D structures."""
        # Ensure inputs are lists for batch processing
        if isinstance(query_smiles_list, str): query_smiles_list = [query_smiles_list]
        if isinstance(database_smiles_list, str): database_smiles_list = [database_smiles_list]
        
        # Build completely stacked 2D Feature Matrices
        query_fingerprints = np.vstack([self._get_fingerprint(s) for s in query_smiles_list])
        database_fingerprints = np.vstack([self._get_fingerprint(s) for s in database_smiles_list])
        
        # If matching lists, compute diagonal directly
        if len(query_smiles_list) == len(database_smiles_list) and len(query_smiles_list) > 1:
            intersection = np.sum(query_fingerprints * database_fingerprints, axis=1)
            union = np.sum(query_fingerprints, axis=1) + np.sum(database_fingerprints, axis=1) - intersection
            union[union == 0] = 1.0
            return intersection / union
        
        # Otherwise compute full cross-similarity matrix
        full_matrix = SimilarityEngine.calculate_tanimoto(query_fingerprints=query_fingerprints, database_fingerprints=database_fingerprints)
        return full_matrix.flatten() if len(query_smiles_list) == 1 and len(database_smiles_list) == 1 else full_matrix

    def get_phenotypic_similarity(self, query_id_list, database_id_list):
        """Vectorized Cosine similarity for side-effect overlap using CSR matrices."""
        if not isinstance(query_id_list, (list, np.ndarray, pd.Series, tuple)): query_id_list = [query_id_list]
        if not isinstance(database_id_list, (list, np.ndarray, pd.Series, tuple)): database_id_list = [database_id_list]
        
        num_queries = len(query_id_list)
        num_database = len(database_id_list)
        
        # Map IDs to physical row indices, isolating missing IDs as -1
        query_indices = [self.pheno_idx_map.get(i, -1) for i in query_id_list]
        database_indices = [self.pheno_idx_map.get(i, -1) for i in database_id_list]
        
        # Identify which drugs actually have phenotypic data
        query_valid_mask = np.array(query_indices) != -1
        database_valid_mask = np.array(database_indices) != -1
        
        # Fast element-wise diagonal computation for equal length queries
        if num_queries == num_database and num_queries > 1:
            results = np.zeros(num_queries)
            valid_mask = query_valid_mask & database_valid_mask
            if np.any(valid_mask):
                q_valid_indices = [query_indices[idx] for idx in range(num_queries) if valid_mask[idx]]
                d_valid_indices = [database_indices[idx] for idx in range(num_queries) if valid_mask[idx]]
                
                q_vecs = self.pheno_matrix_sparse[q_valid_indices].toarray()
                d_vecs = self.pheno_matrix_sparse[d_valid_indices].toarray()
                
                dot_prod = np.sum(q_vecs * d_vecs, axis=1)
                norms_q = np.linalg.norm(q_vecs, axis=1)
                norms_d = np.linalg.norm(d_vecs, axis=1)
                norms_q[norms_q == 0] = 1.0
                norms_d[norms_d == 0] = 1.0
                scores = dot_prod / (norms_q * norms_d)
                results[valid_mask] = scores
            return results

        # Pre-allocate output matrix of zeros
        results_matrix = np.zeros((num_queries, num_database))
        
        if not np.any(query_valid_mask) or not np.any(database_valid_mask):
            return results_matrix.flatten() if num_queries==1 and num_database==1 else results_matrix
 
        # Extract only the valid rows into dense numpy arrays
        query_valid_indices = [i for i in query_indices if i != -1]
        database_valid_indices = [i for i in database_indices if i != -1]
        
        query_phenotype_vectors = self.pheno_matrix_sparse[query_valid_indices].toarray()
        database_phenotype_vectors = self.pheno_matrix_sparse[database_valid_indices].toarray()
        
        # Use Cosine Similarity to support both binary and continuous imputed phenotypic vectors
        cosine_scores = cosine_similarity(query_phenotype_vectors, database_phenotype_vectors)
        
        # Scatter valid results back into the padded zero-matrix
        query_mask_positions = np.where(query_valid_mask)[0]
        database_mask_positions = np.where(database_valid_mask)[0]
        
        for i, q_raw_idx in enumerate(query_mask_positions):
            for j, d_raw_idx in enumerate(database_mask_positions):
                results_matrix[q_raw_idx, d_raw_idx] = cosine_scores[i, j]
                
        return results_matrix.flatten() if num_queries == 1 and num_database == 1 else results_matrix

    def predict_fusion_score(self, query_drugs, database_drugs, weight_pheno=None):
        """
        Vectorized Fusion.
        query_drugs and database_drugs can be single dictionaries/Series or lists of them.
        Each must have 'smiles' and 'id' keys.
        """
        is_single_comparison = isinstance(query_drugs, (dict, pd.Series))
        if is_single_comparison:
            query_drugs = [query_drugs]
            database_drugs = [database_drugs]
            
        query_smiles = [d['smiles'] for d in query_drugs]
        database_smiles = [d['smiles'] for d in database_drugs]
        query_ids = [d['id'] for d in query_drugs]
        database_ids = [d['id'] for d in database_drugs]
        
        # Compute heavy matrices in bulk using purely vectorized core modules
        chemical_scores = self.get_chemical_similarity(query_smiles, database_smiles)
        phenotypic_scores = self.get_phenotypic_similarity(query_ids, database_ids)
        
        if weight_pheno is None:
            weight_pheno = getattr(settings, 'FUSION_WEIGHT_PHENO', 1.0)
            
        # Dynamically switch to chemical similarity wherever phenotypic data is fully missing (score is exactly 0)
        final_scores = np.where(phenotypic_scores == 0, chemical_scores, (weight_pheno * phenotypic_scores) + ((1 - weight_pheno) * chemical_scores))
        
        return final_scores[0] if is_single_comparison else final_scores

# Example Usage logic
if __name__ == "__main__":
    # This would normally be fed from your database
    drug_a = {'id': 1, 'smiles': 'CC(=O)OC1=CC=CC=C1C(=O)O'} # Aspirin
    drug_b = {'id': 2, 'smiles': 'CN1C2CCC1C(C(C2)OC(=O)C3=CC=CC=C3)C(=O)OC'} # Cocaine
    
    model = AdvancedFusionModel()
    score = model.predict_fusion_score(drug_a, drug_b)
    print(f"Combined Fusion Similarity Score: {score:.4f}")