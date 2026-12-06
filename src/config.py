import os
from pathlib import Path

# Automatic Project Root Detection
# (Finds the folder where 'src' lives)
SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Load .env automatically so credentials never need to be hard-coded in source
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass  # python-dotenv optional; set env vars manually if not installed

class Config:
    # Database — credentials must be set via environment variables or a .env file.
    # Never hard-code credentials in source. Copy .env.example → .env and fill in values.
    DB_USER = os.getenv("POSTGRES_USER")
    DB_PASS = os.getenv("POSTGRES_PASSWORD")
    DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
    DB_PORT = os.getenv("DB_PORT", "5435")
    DB_NAME = os.getenv("DB_NAME", "medical_safety_db")
    
    @property
    def DB_URL(self):
        return f"postgresql://{self.DB_USER}:{self.DB_PASS}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    # File Paths (Centralized!)
    # Note: We added the HIN_FEATURES path here
    CHEMICAL_FEATURES = DATA_DIR / "chemical_fingerprints.pkl"
    NETWORK_FEATURES = DATA_DIR / "network_features.pkl"
    HIN_FEATURES = DATA_DIR / "hin_transition_matrix.npz"

    # ⚙️ --- ML HYPERPARAMETERS --- ⚙️
    
    # 0. FUSION TIER WEIGHTS
    FUSION_WEIGHT_PHENO = 1.0  # Data-tuned optimal weight (prev 0.6)


    # 1. PPI-ONLY MODEL (Local Clusters)
    # High probability because we trust direct neighbors    # Random Walk with Restart (Tier 2 PPI) Parameters
    PPI_RWR_RESTART_PROB: float = 0.1  # Optimized via Grid Search (AUROC: 0.7608, AUPR: 0.4084)
    PPI_RWR_MAX_ITER: int = 100
    PPI_RWR_TOLERANCE: float = 1e-6

    # Tier 2: Global Interactome Paths
    GLOBAL_NETWORK_FEATURES: str = os.path.join(PROJECT_ROOT, 'data', 'processed', 'global_network_features.pkl')

    # Tier 3: Heterogeneous Meta-Paths
    HIN_GENOMIC_FEATURES: str = os.path.join(PROJECT_ROOT, 'data', 'processed', 'hin_genomic_features.pkl')
    HIN_PHENOTYPIC_FEATURES: str = os.path.join(PROJECT_ROOT, 'data', 'processed', 'hin_phenotypic_features.pkl')
    HIN_PHENOTYPIC_IMPUTED_FEATURES: str = os.path.join(PROJECT_ROOT, 'data', 'processed', 'hin_phenotypic_imputed_features.pkl')

    # 2. HETEROGENEOUS MODEL (Global/Long Bridges)
    # Low probability (0.15) to allow the walker to cross from Drug -> Target -> Protein.
    HIN_RWR_RESTART_PROB = 0.05 
    HIN_RWR_MAX_ITER = 100
    HIN_RWR_TOLERANCE = 1e-6 

# Singleton instance
settings = Config()