# Setup on a new computer

This guide is for a person, or a Claude Code session, setting the project up on another machine. Follow it top to bottom. Every command runs from the repository root. Commands are written for Windows PowerShell; on macOS/Linux, use `source .venv/bin/activate` and forward slashes.

**Two routes:**
- **Route A, download the data (recommended, about 15 minutes).** The processed features and a database dump are a GitHub release download.
- **Route B, rebuild from raw sources (hours).** Only needed if no working copy exists.

Either way, the results and the strict-test findings are in `outputs/*.json` and `docs/tier4-strict-test-findings.md`. Reading those needs no setup at all.

---

## 1. Prerequisites

| Tool | Version used | Notes |
|---|---|---|
| Python | 3.12 | 3.11+ should work |
| Docker Desktop | any recent | runs PostgreSQL 15 |
| Git | any | |
| GitHub CLI (`gh`) | optional | the easiest way to download the data release |

There is no GPU requirement. Everything below runs on CPU.

## 2. Code and Python environment

```powershell
git clone https://github.com/SimonaAndreeva/Medical-Safety-Assistant-.git
cd Medical-Safety-Assistant-
git checkout feature/graph-optimization
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Versions known to work: torch 2.12 (CPU), rdkit 2025.9, numpy 2.4, pandas 2.3, scipy 1.17, scikit-learn 1.8, SQLAlchemy 2.0, networkx 3.6.

`torch_geometric` is **not** required for the evaluation scripts in this guide: they install a small stand-in for `HeteroData` when it is missing (see `src/evaluation/analyze_tier4_attention.py`). The older Tier 4 scripts that import `src/data/pyg_dataset.py` directly (`evaluate_gnn_kfold.py`, `src/optimization/train_gnn*.py`) need `pip install torch_geometric`.

The notebooks in `notebooks/` need Jupyter: `pip install jupyter`.

## 3. Credentials

```powershell
copy .env.example .env
```

Then set these values in `.env`:

```
POSTGRES_USER=admin
POSTGRES_PASSWORD=12345
POSTGRES_DB=medical_safety_db
```

Use exactly these. Several ETL scripts hard-code `admin:12345` (`src/etl/*.py`, `src/pipelines/test_fusion_model.py`), so other values break them. The database only listens on localhost.

## 4. Start the database

```powershell
docker compose up -d db
```

This starts `safety_db` on **port 5435** and creates the empty tables from `sql/init.sql`. Check it:

```powershell
docker exec safety_db psql -U admin -d medical_safety_db -c "\dt"
```

The second service in `docker-compose.yml`, `source_db` (raw DrugCentral, port 5433), is only needed for Route B.

---

## Route A: download the data release

`data/` is git-ignored, so `git clone` never brings the data. Instead, the processed features and a database dump are attached to the GitHub release **`data-v1`**: https://github.com/SimonaAndreeva/Medical-Safety-Assistant-/releases/tag/data-v1

The asset is `medical-safety-data-v1.zip`, about 109 MB. It contains:
- `data/processed/`: 11 feature files the models read
- `medical_safety_db.dump`: the PostgreSQL database (drugs, interactions, targets, protein links)

The repository is private, so the person downloading needs access to it.

### A1. Download and unzip into the repository root

With the GitHub CLI (`gh auth login` first if needed):

```powershell
gh release download data-v1 --repo SimonaAndreeva/Medical-Safety-Assistant-
Expand-Archive medical-safety-data-v1.zip -DestinationPath . -Force
```

Or download the zip from the release page in a browser and unzip it into the repository root. Either way, you should end up with `data/processed/` and `medical_safety_db.dump` next to `README.md`.

### A2. Restore the database

The database must be running (step 4).

```powershell
docker cp medical_safety_db.dump safety_db:/tmp/medical_safety_db.dump
docker exec safety_db pg_restore -U admin -d medical_safety_db --clean --if-exists --no-owner /tmp/medical_safety_db.dump
```

The zip and the dump are git-ignored, so they can stay where they are.

Then go to **5. Check that it works**.

### Publishing new data (maintainer only)

If the processed features or the database change, make a new release so others get the update. Don't redirect `pg_dump` output with `>` in Windows PowerShell 5.1: it re-encodes the bytes and corrupts the dump.

```powershell
docker exec safety_db pg_dump -U admin -d medical_safety_db -Fc -f /tmp/medical_safety_db.dump
docker cp safety_db:/tmp/medical_safety_db.dump .
tar -a -c -f medical-safety-data-v2.zip data/processed medical_safety_db.dump   # keeps the data/processed/ path; Compress-Archive would drop it
gh release create data-v2 medical-safety-data-v2.zip --title "Data v2" --notes "What changed"
```

Then update the release name in this guide.

---

## Route B: rebuild from raw sources

This route is slow and was not re-run end to end while writing this guide. Expect to fix small things.

### B1. Raw files in `data/raw/`

| File | Source |
|---|---|
| `drugcentral.sql.gz` (about 1.4 GB) | DrugCentral database dump, https://drugcentral.org/download |
| `meddra_all_se.tsv.gz` | SIDER 4.1, http://sideeffects.embl.de/download/ |
| `string_db/9606.protein.physical.links.v12.0.txt.gz` | STRING v12, human (9606), https://string-db.org/cgi/download |
| `string_db/9606.protein.aliases.v12.0.txt.gz` | STRING v12, same page |

OmniPath is downloaded automatically by `load_ppi.py`.

### B2. Start the source database too

```powershell
docker compose up -d
```

The first start restores the 1.4 GB DrugCentral dump into `raw_drugcentral` (port 5433). That can take 30+ minutes. Wait until `docker logs raw_drugcentral` says it is ready to accept connections.

### B3. Load and build, in this order

**Known issue:** `src/etl/load_drugs.py` writes to port **5432**, but the database is on **5435**. Change `5432` to `5435` in its `DST_DB_URL` before running it.

```powershell
$env:PYTHONPATH="."
$env:PYTHONIOENCODING="utf-8"

# database tables
python src/etl/load_drugs.py
python src/etl/load_targets.py
python src/etl/load_ppi.py
python src/etl/build_global_interactome.py
python src/etl/extract_pubchem_mapping.py
python src/etl/build_phenotypic_matrix.py

# feature files in data/processed/
python src/pipelines/build_chemical_space.py
python src/features/precompute_ppi_rwr.py
python src/features/precompute_global_ppi_rwr.py
python src/models/tier_3_hin/matrix_builder.py
python src/features/precompute_hin_genomic_rwr.py
python src/features/precompute_hin_phenotypic_rwr.py
```

**Caveat:** with the current feature files, Tier 2 and Tier 3 give 0.617 and 0.590 AUROC on the original negatives, not the published 0.7851 and 0.7901 (see `docs/tier4-strict-test-findings.md`). A rebuild may differ again.

---

## 5. Check that it works

Run these from the repository root, with the venv active and the database up.

**Smoke test (about 20 seconds).** It scores Tiers 1–3 on the strict test and rewrites `outputs/tiers_matched_negatives.json`. If `git diff` then shows nothing, the setup reproduces the committed results exactly.

```powershell
$env:PYTHONIOENCODING="utf-8"
python -m src.evaluation.evaluate_tiers_matched
git diff --stat outputs/
```

**Unit tests** (from the README):

```powershell
python tests/test_similarity_unit.py
python tests/test_chemical.py
python tests/test_network.py
```

**Interactive search:** `python main.py`, then type a drug name such as `sildenafil`.

## 6. Reproduce the Tier 4 results (slow)

Each of these trains 5 folds on CPU and takes tens of minutes, longer at 100 epochs. They overwrite the matching file in `outputs/`.

```powershell
python -m src.evaluation.evaluate_gnn_kfold_matched     # strict test, original Tier 4 -> tier4_matched_negatives.json
python -m src.evaluation.tier4_fix_and_controls         # order-free Tier 4 + positive controls -> tier4_fix_and_controls.json
python -m src.evaluation.tier4_attention_by_group       # learned attention weights -> tier4_attention_by_group.json
python -m src.evaluation.analyze_tier4_attention        # popularity-shortcut checks -> tier4_attention_symmetry.json
```

`evaluate_tiers_matched` (step 5) reads `tier4_matched_negatives.json`, so if you rerun the first one, rerun step 5 after it.

---

## Notes for Claude Code

- **Where to run:** run everything from the repository root as modules (`python -m src.evaluation.<name>`) or with `PYTHONPATH=.`. Imports use `src.…`.
- **Encoding on Windows:** non-English Windows consoles (e.g. cp1251) crash on the `✅`/`→` characters the scripts print. Set `PYTHONIOENCODING=utf-8`, or call `sys.stdout.reconfigure(encoding='utf-8')`.
- **Database settings:** the DB URL comes from `src/config.py` (`.env` plus `DB_HOST` 127.0.0.1, `DB_PORT` 5435, `DB_NAME` medical_safety_db). Use 127.0.0.1, not `localhost`: IPv6 `localhost` fails on some Windows setups.
- **Stale model file:** `data/processed/models/drug_safety_han.pth` is from an older setup (pheno dim 2048) and is not the reported model. The evaluation scripts train their own models and don't load it.
- **What to read first for context:** `docs/tier4-strict-test-findings.md` (what is true now).
- **What isn't committed:** the thesis drafts and the conference presentation live only on the author's machine. The data is the `data-v1` release, not git.
