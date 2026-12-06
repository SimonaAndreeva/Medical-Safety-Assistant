import os
import sys
import pandas as pd
from sqlalchemy import create_engine
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.config import settings

# --- CONFIGURATION ---
# Source: DrugCentral (Port 5433)
import os
from src.config import settings  # loads .env
SRC_DB_URL = os.environ["DRUGCENTRAL_DB_URL"]  # raw DrugCentral DB, set in .env
def load_targets():
    print("Connecting to databases...")
    src_engine = create_engine(SRC_DB_URL)
    dst_engine = create_engine(settings.DB_URL)

    print("\nBuilding Drug ID Map...")
    # We need to know which internal ID belongs to which DrugCentral ID
    # so we can link the targets correctly.
    map_query = "SELECT external_id, id FROM drugs"
    id_map = pd.read_sql(map_query, dst_engine)
    
    # Create dictionary: {'276': 5, '277': 6...}
    # This maps "DrugCentral ID" -> "Medical Safety DB ID"
    id_dict = dict(zip(id_map.external_id, id_map.id))
    print(f"   -> Found {len(id_dict)} drugs in your database.")

    print("\nAltering destination schema to support affinity columns...")
    from sqlalchemy import text
    with dst_engine.connect() as conn:
        conn.execute(text("ALTER TABLE drug_targets ADD COLUMN IF NOT EXISTS affinity_value DOUBLE PRECISION;"))
        conn.execute(text("ALTER TABLE drug_targets ADD COLUMN IF NOT EXISTS affinity_type TEXT;"))
        conn.commit()

    print("\nLoading Drug Targets (Bioactivity with affinities)...")
    
    # Query to join activity table with target details and extract affinity values
    query_targets = """
    SELECT 
        a.struct_id::text,
        t.accession as target_uniprot_id,
        t.name as target_name,
        a.act_type as action_type,
        a.act_value as affinity_value,
        a.act_type as affinity_type
    FROM act_table_full a
    JOIN target_component t ON a.target_id = t.id
    WHERE t.accession IS NOT NULL
    """
    
    # Load raw data from Source
    df_targets = pd.read_sql(query_targets, src_engine)
    print(f"   -> Extracted {len(df_targets)} raw interactions.")
    
    # Map 'struct_id' to internal 'drug_id'
    df_targets['drug_id'] = df_targets['struct_id'].map(id_dict)
    
    # Drop rows where the drug doesn't exist in clean DB
    df_targets = df_targets.dropna(subset=['drug_id'])
    
    # Convert affinity values to numeric, mapping missing values to default baseline (5.0)
    df_targets['affinity_value'] = pd.to_numeric(df_targets['affinity_value'], errors='coerce').fillna(5.0)
    df_targets['affinity_type'] = df_targets['affinity_type'].fillna('Ki')
    
    # Group by drug and target, consolidating parallel measurements into median values
    print("   -> Aggregating duplicate drug-target interactions by median affinity...")
    df_targets = df_targets.groupby(['drug_id', 'target_uniprot_id'], as_index=False).agg({
        'target_name': 'first',
        'action_type': 'first',
        'affinity_value': 'median',
        'affinity_type': 'first'
    })
    
    print(f"   -> Saving {len(df_targets)} verified, aggregated target interactions...")

    # Save to 'drug_targets' table
    df_targets[['drug_id', 'target_name', 'target_uniprot_id', 'action_type', 'affinity_value', 'affinity_type']].to_sql(
        'drug_targets', 
        dst_engine, 
        if_exists='append', 
        index=False, 
        method='multi', 
        chunksize=1000
    )
    print("Success! Targets loaded.")

if __name__ == "__main__":
    load_targets()