import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.feature_encoder import FeatureEncoder

class DrugSafetyHAN(nn.Module):
    def __init__(self, genomic_dim, pheno_dim, hidden_dim=64):
        super(DrugSafetyHAN, self).__init__()
        
        # 1. Intrinsic Feature Projection (Solves Cold-Start)
        # We strictly use intrinsic Tier 1 features (Chemical/Phenotypic)
        # FeatureEncoder handles the Learnable Null Embedding for missing phenotypic data.
        self.feature_encoder = FeatureEncoder(chem_dim=genomic_dim, pheno_dim=pheno_dim, hidden_dim=hidden_dim)

        # 2. Heterogeneous Attention Vectors (HAN)
        # Learns to score the biological importance of Genomic vs Phenotypic pathways per prediction.
        self.meta_attention = nn.Parameter(torch.Tensor(2, hidden_dim))
        nn.init.xavier_uniform_(self.meta_attention)

        # 3. Final Multi-Layer Perceptron (MLP) DDI Classifier
        # Evaluates the concatenation of both drugs' fused embeddings to determine interaction risk.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_genomic_i, x_pheno_i, x_genomic_j, x_pheno_j):
        """
        Calculates the DDI interaction logit between Drug i and Drug j.
        Returns raw logits (no sigmoid) — use BCEWithLogitsLoss during training
        and apply torch.sigmoid() explicitly at inference time.
        """

        def embed_drug(xg, xp):
            h_g, h_p = self.feature_encoder(xg, xp)

            # Numerically stable attention via log-sum-exp (F.softmax handles this internally)
            logit_g = torch.sum(h_g * self.meta_attention[0], dim=1, keepdim=True)
            logit_p = torch.sum(h_p * self.meta_attention[1], dim=1, keepdim=True)
            logits  = torch.cat([logit_g, logit_p], dim=1)   # (batch, 2)
            weights = F.softmax(logits, dim=1)
            alpha_g = weights[:, 0:1]
            alpha_p = weights[:, 1:2]

            h_fused = (alpha_g * h_g) + (alpha_p * h_p)
            return h_fused

        z_i = embed_drug(x_genomic_i, x_pheno_i)
        z_j = embed_drug(x_genomic_j, x_pheno_j)

        z_pair = torch.cat([z_i, z_j], dim=1)
        # Return raw logits — caller must use BCEWithLogitsLoss or apply sigmoid
        return self.classifier(z_pair).squeeze()
