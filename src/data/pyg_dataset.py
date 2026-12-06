import torch
import numpy as np
import pickle
import os
import sys
import pandas as pd

# Ensure local imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings
from torch_geometric.data import HeteroData

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def build_hetero_data(train_drug_ids=None):
    """
    Build the HeteroData object for the HAN model.

    Args:
        train_drug_ids: Optional set/list of drug IDs that belong to the training split.
            When provided, ATC-cohort imputation for missing phenotypic vectors uses ONLY
            drugs in this set — preventing test-drug features from leaking training-set
            phenotypic information during cross-validation.
            When None (default), all available drugs are used (original behaviour).
    """
    print("🌍 Compiling Master Knowledge Graph into PyTorch Geometric HeteroData...")

    from sqlalchemy import create_engine
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from src.evaluation.evaluate_ablation import load_all_drugs

    db_engine    = create_engine(settings.DB_URL)
    all_drugs_df = load_all_drugs(db_engine)
    drug_ids     = all_drugs_df['id'].tolist()
    num_drugs    = len(drug_ids)

    # Determine which drug IDs may contribute to ATC imputation
    imputation_allowed_ids = set(train_drug_ids) if train_drug_ids is not None else None
    
    # 1. Load Tier 3 isolated footprints (Dict mappings)
    genomic_dict = load_pkl(settings.HIN_GENOMIC_FEATURES)
    pheno_dict = load_pkl(settings.HIN_PHENOTYPIC_FEATURES)
    
    # 2. Extract dimensions automatically from the first valid record
    genomic_dims = len(next(iter(genomic_dict.values())))
    pheno_dims = len(next(iter(pheno_dict.values())))

    # 3. Stack dicts into strict 2D matrices aligned precisely with the SQL registry
    genomic_matrix = np.zeros((num_drugs, genomic_dims), dtype=np.float32)
    pheno_matrix = np.zeros((num_drugs, pheno_dims), dtype=np.float32)

    # 4. Load ATC codes for taxonomical phenotypic imputation
    print("   -> Loading ATC codes for phenotypic imputation...")
    df_atc = pd.read_sql("SELECT drug_id, atc_code FROM drug_atc_codes", db_engine)
    
    # Group drugs by ATC prefixes at different levels
    atc_levels = {
        5: {},  # Level 4 prefix (e.g. M01AE)
        4: {},  # Level 3 prefix (e.g. M01A)
        3: {}   # Level 2 prefix (e.g. M01)
    }
    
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
                
    # List of drug ATC mappings for quick lookup
    drug_to_atc = df_atc.groupby('drug_id')['atc_code'].apply(list).to_dict()

    print("   -> Aligning drug features & running ATC phenotypic imputation...")
    imputed_count = 0
    
    for i, d_id in enumerate(drug_ids):
        # Align genomic features
        if d_id in genomic_dict:
            genomic_matrix[i] = genomic_dict[d_id]
            
        # Align phenotypic features
        if d_id in pheno_dict:
            pheno_matrix[i] = pheno_dict[d_id]
        else:
            # Impute missing phenotypic features using ATC taxonomy cohort average
            atc_codes = drug_to_atc.get(d_id, [])
            imputed_vector = None
            
            # Try progressively shorter prefixes (Level 4 down to Level 2)
            for level in [5, 4, 3]:
                cohort_drugs = []
                for code in atc_codes:
                    prefix = code[:level]
                    if len(prefix) == level and prefix in atc_levels[level]:
                        cohort_drugs.extend(atc_levels[level][prefix])
                
                cohort_drugs = list(set(cohort_drugs))
                # Find which cohort drugs actually have SIDER phenotypic vectors
                # Restrict cohort to training-set drugs when a split is provided
                if imputation_allowed_ids is not None:
                    cohort_drugs = [c for c in cohort_drugs if c in imputation_allowed_ids]

                valid_cohort = [c for c in cohort_drugs if c in pheno_dict]

                if valid_cohort:
                    cohort_vectors = [pheno_dict[c] for c in valid_cohort]
                    imputed_vector = np.mean(cohort_vectors, axis=0)
                    break
            
            if imputed_vector is not None:
                pheno_matrix[i] = imputed_vector
                imputed_count += 1

    print(f"   -> Imputed {imputed_count} missing drug phenotypic vectors using ATC cohorts.")

    # 5. Convert explicit matrices to PyTorch Tensors
    x_genomic = torch.tensor(genomic_matrix, dtype=torch.float32)
    x_pheno_sparse = torch.tensor(pheno_matrix, dtype=torch.float32)

    # 6. Construct the Graph Attention Data Object
    data = HeteroData()
    
    # Assign both matrices as properties of the 'drug' node
    data['drug'].x_genomic = x_genomic
    data['drug'].x_pheno = x_pheno_sparse
    
    data.num_drugs = num_drugs
    data.genomic_dims = genomic_dims
    data.pheno_dims = pheno_dims

    print(f"✅ HeteroData compiled successfully for {num_drugs} drugs. Genomic dims: {genomic_dims}, Pheno dims: {pheno_dims}")
    return data

if __name__ == "__main__":
    try:
        data = build_hetero_data()
        print(data)
    except Exception as e:
        print(f"Failed to build PyG data structure: {e}")
