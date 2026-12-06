import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureEncoder(nn.Module):
    """
    Intrinsic Feature Projection Module
    Projects Tier 1 data (chemical and phenotypic intrinsic features) into a dense embedding space.
    Solves the cold-start problem by generating inductive embeddings without relying on network topology (RWR).
    """
    def __init__(self, chem_dim=2048, pheno_dim=1000, hidden_dim=64):
        super(FeatureEncoder, self).__init__()
        
        # Linear projection for chemical (genomic) features
        self.chem_encoder = nn.Linear(chem_dim, hidden_dim)
        
        # Linear projection for phenotypic features
        self.pheno_encoder = nn.Linear(pheno_dim, hidden_dim)
        
        # Learnable null embedding for missing phenotypic data
        # Because phenotypic data has a high missing rate (Sparsity Paradox)
        self.pheno_null_embedding = nn.Parameter(torch.Tensor(1, hidden_dim))
        nn.init.xavier_uniform_(self.pheno_null_embedding)

    def forward(self, x_chem, x_pheno):
        """
        Args:
            x_chem: Chemical/Genomic feature vectors (batch_size, chem_dim)
            x_pheno: Phenotypic feature vectors (batch_size, pheno_dim)
            
        Returns:
            h_chem, h_pheno: Dense embeddings (batch_size, hidden_dim)
        """
        # Project chemical features
        h_chem = F.relu(self.chem_encoder(x_chem))
        
        # Project phenotypic features
        h_pheno_raw = F.relu(self.pheno_encoder(x_pheno))
        
        # Dynamically determine which drugs are missing phenotypic data
        # If the input vector is entirely zeros, we assume it's missing.
        has_pheno_mask = (torch.sum(torch.abs(x_pheno), dim=-1, keepdim=True) > 0).float()
        
        # Apply learnable null embedding where phenotypic data is missing
        h_pheno = (has_pheno_mask * h_pheno_raw) + ((1.0 - has_pheno_mask) * self.pheno_null_embedding)
        
        return h_chem, h_pheno
