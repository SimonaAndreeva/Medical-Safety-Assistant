import os
import sys
import gzip
import urllib.request
import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from tqdm import tqdm

# Ensure src is in the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings

def download_file(url, local_path):
    if not os.path.exists(local_path):
        print(f"Downloading {url}...")
        # Add a progress bar to the urllib request
        with tqdm(unit='B', unit_scale=True, unit_divisor=1024, miniters=1, desc=os.path.basename(local_path)) as t:
            def reporthook(blocknum, blocksize, totalsize):
                t.total = totalsize
                t.update(blocknum * blocksize - t.n)
            urllib.request.urlretrieve(url, local_path, reporthook=reporthook)
    else:
        print(f"{local_path} already exists. Skipping download.")

def build_global_interactome():
    """
    Step 1: Download the STRING v12 human physical links.
    Step 2: Filter for high confidence (score > 700).
    Step 3: Download the STRING aliases file to map ENSP -> UniProt.
    Step 4: Resolve IDs and safely inject into a separate DB table `global_protein_interactions`.
    """
    print("="*60)
    print("BUILDING GLOBAL HUMAN INTERACTOME (Separate Pipeline)")
    print("="*60)
    
    data_dir = os.path.join("data", "raw", "string_db")
    os.makedirs(data_dir, exist_ok=True)
    
    # --- 1. DOWNLOAD RAW DATA ---
    links_url = "https://stringdb-downloads.org/download/protein.physical.links.v12.0/9606.protein.physical.links.v12.0.txt.gz"
    links_file = os.path.join(data_dir, "9606.protein.physical.links.v12.0.txt.gz")
    download_file(links_url, links_file)
    
    aliases_url = "https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz"
    aliases_file = os.path.join(data_dir, "9606.protein.aliases.v12.0.txt.gz")
    download_file(aliases_url, aliases_file)
    
    # --- 2. FILTER HIGH CONFIDENCE EDGES ---
    print("\nLoading and filtering physical interactome...")
    df_links = pd.read_csv(links_file, sep=" ")
    print(f"Total RAW physical edges: {len(df_links):,}")
    
    # Keep only highly confident, physically proven interactions
    df_links = df_links[df_links['combined_score'] >= 700]
    print(f"Filtered High-Confidence edges (Score > 700): {len(df_links):,}")
    
    # --- 3. MAP IDs TO UNIPROT ---
    print("\nLoading alias metadata to resolve ENSP into UniProt Accession...")
    df_aliases = pd.read_csv(aliases_file, sep="\t", usecols=[0, 1, 2], names=["string_protein_id", "alias", "source"], header=0)
    
    # Filter for UniProt Accession mapping
    uniprot_aliases = df_aliases[df_aliases['source'].str.contains('UniProt_AC', na=False, case=False)]
    
    # Create mapping dictionary mapping ENSP -> UniProt
    # If an ENSP maps to multiple UniProts, we take the first mapped accession for simplicity
    mapping_dict = dict(zip(uniprot_aliases['string_protein_id'], uniprot_aliases['alias']))
    print(f"Successfully mapped {len(mapping_dict):,} STRING proteins to UniProt Accessions.")
    
    # Apply mapping
    print("\nTranslating edges to UniProt nomenclature...")
    df_links['protein_a_uniprot'] = df_links['protein1'].map(mapping_dict)
    df_links['protein_b_uniprot'] = df_links['protein2'].map(mapping_dict)
    
    # Drop interactions where either side couldn't be resolved to UniProt
    initial_len = len(df_links)
    df_mapped = df_links.dropna(subset=['protein_a_uniprot', 'protein_b_uniprot'])
    df_mapped = df_mapped[['protein_a_uniprot', 'protein_b_uniprot', 'combined_score']]
    print(f"ID Mapping successful. Retained {len(df_mapped):,} pure UniProt-UniProt edges (Dropped {initial_len - len(df_mapped):,} unmapped edges).")
    
    # We must ensure there are no self-loops (protein binding to itself artificially padding the graph)
    df_mapped = df_mapped[df_mapped['protein_a_uniprot'] != df_mapped['protein_b_uniprot']]
    print(f"Final safe edge count after self-loop removal: {len(df_mapped):,}")
    
    # --- 4. MERGE WITH VALIDATED LOCAL BASELINE ---
    print("\nUnifying and Deduplicating with Local Baseline using Consolidated Weights...")
    engine = create_engine(settings.DB_URL)
    
    # Alphabetical sorting to prevent A-B vs B-A duplicates in STRING
    p_min_m = np.minimum(df_mapped['protein_a_uniprot'], df_mapped['protein_b_uniprot'])
    p_max_m = np.maximum(df_mapped['protein_a_uniprot'], df_mapped['protein_b_uniprot'])
    df_mapped = df_mapped.copy()
    df_mapped['protein_a_uniprot'] = p_min_m
    df_mapped['protein_b_uniprot'] = p_max_m

    try:
        df_local = pd.read_sql("SELECT protein_a_uniprot, protein_b_uniprot, consensus_score FROM protein_interactions", engine)
        
        # Alphabetical sorting to prevent A-B vs B-A duplicates in OmniPath
        p_min_l = np.minimum(df_local['protein_a_uniprot'], df_local['protein_b_uniprot'])
        p_max_l = np.maximum(df_local['protein_a_uniprot'], df_local['protein_b_uniprot'])
        df_local = df_local.copy()
        df_local['protein_a_uniprot'] = p_min_l
        df_local['protein_b_uniprot'] = p_max_l
        
        # Group and deduplicate within datasets first
        df_local = df_local.groupby(['protein_a_uniprot', 'protein_b_uniprot'], as_index=False)['consensus_score'].max()
        df_mapped = df_mapped.groupby(['protein_a_uniprot', 'protein_b_uniprot'], as_index=False)['combined_score'].max()
        
        # Merge on edge keys
        df_merged = pd.merge(df_mapped, df_local, on=['protein_a_uniprot', 'protein_b_uniprot'], how='outer')
        
        # Calculate scaled individual probabilities
        s_s = df_merged['combined_score'].fillna(0.0) / 1000.0
        c_score = df_merged['consensus_score'].fillna(0.0)
        s_o = np.where(c_score > 0, 1.0 - (0.5 ** c_score), 0.0)
        
        # Consolidate using joint probability formula
        s_consolidated = 1.0 - (1.0 - s_s) * (1.0 - s_o)
        
        df_unified = pd.DataFrame({
            'protein_a_uniprot': df_merged['protein_a_uniprot'],
            'protein_b_uniprot': df_merged['protein_b_uniprot'],
            'combined_score': s_consolidated * 1000.0
        })
        print(f"Union & Tensor-level Deduplication successful! Master Global Edges: {len(df_unified):,}")
    except Exception as e:
        print(f"Merge failed (possibly local db missing). Proceeding with global only. Error: {e}")
        df_unified = df_mapped.groupby(['protein_a_uniprot', 'protein_b_uniprot'], as_index=False)['combined_score'].max()

    # --- 5. ISOLATED DATABASE INGESTION ---
    print("\nPushing isolated dataset to `global_protein_interactions` in PostgreSQL...")
    df_unified.to_sql('global_protein_interactions', engine, if_exists='replace', index=False)
    
    # Verify indexes are created securely on the isolated table
    print("Building exact indexing to prevent query timeouts...")
    with engine.connect() as con:
        try:
            con.execute("CREATE INDEX IF NOT EXISTS idx_global_protein_a ON global_protein_interactions (protein_a_uniprot);")
            con.execute("CREATE INDEX IF NOT EXISTS idx_global_protein_b ON global_protein_interactions (protein_b_uniprot);")
        except Exception as e:
            print(f"Warning on index creation (safe to ignore if already built): {e}")

    print("\nGLOBAL INTERACTOME BUILD COMPLETE. Baseline database untouched.")

if __name__ == "__main__":
    build_global_interactome()
