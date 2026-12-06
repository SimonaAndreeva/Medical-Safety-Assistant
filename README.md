# Medical Safety Assistant: Multi-Layered Prediction of Drug-Drug Interactions

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Database: PostgreSQL 15](https://img.shields.io/badge/Database-PostgreSQL%2015-blue.svg)](https://www.postgresql.org/)
[![Framework: PyTorch Geometric](https://img.shields.io/badge/Framework-PyTorch%20Geometric-red.svg)](https://pytorch-geometric.com/)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--42320--7__32-blue.svg)](https://doi.org/10.1007/978-3-032-42320-7_32)

This repository implements a multi-layered computational framework for the **in-silico prediction of drug-drug interactions (DDIs)** as a research tool for drug-safety screening. The project compares algorithms of increasing topological complexity—from linear vector similarity to deep heterogeneous graph attention networks—to identify hidden toxicological risks arising from polypharmacy.

> [!WARNING]
> **Research code, not for clinical use.** The predictions have not been clinically validated and must not be used to make decisions about patients or medication.

> [!NOTE]
> This project is the code behind a diploma thesis (written in Bulgarian). The thesis text itself is not included in this repository.

## Paper

This code accompanies the paper:

> Simona Andreeva, Asya Andreeva, Hristina Kostadinova, Metodi Traykov. **Evaluating Predictive Models for Drug–Drug Interaction.** In *Computer Science and Education in Computer Science*, Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering (LNICST), pp. 508–519. Springer Nature Switzerland, 2026. [doi:10.1007/978-3-032-42320-7_32](https://doi.org/10.1007/978-3-032-42320-7_32)

After publication I tested the models for shortcut learning and found that the headline Tier 4 score came from a flaw in how the test data was built. I then designed a stricter test and an order-invariant model. See [Re-testing the results](#re-testing-the-results) for what holds up.

If you use this code, please cite the paper:

```bibtex
@inbook{Andreeva_2026,
  title     = {Evaluating Predictive Models for Drug--Drug Interaction},
  author    = {Andreeva, Simona and Andreeva, Asya and Kostadinova, Hristina and Traykov, Metodi},
  booktitle = {Computer Science and Education in Computer Science},
  series    = {Lecture Notes of the Institute for Computer Sciences, Social Informatics and Telecommunications Engineering},
  publisher = {Springer Nature Switzerland},
  year      = {2026},
  pages     = {508--519},
  doi       = {10.1007/978-3-032-42320-7_32},
  isbn      = {9783032423207}
}
```

---

## 1. Project Goal & Scientific Background

In modern clinical practice, polypharmacy (the simultaneous use of multiple drugs) is widespread, particularly among patients with chronic diseases. Unpredictable drug-drug interactions (DDIs) can lead to adverse drug reactions (ADRs) that compromise therapeutic efficacy or cause severe clinical complications.

Given $n$ active compounds, the combinatorial space of unique drug pairs expands quadratically:
$$\text{Unique Drug Pairs} = \frac{n \times (n - 1)}{2}$$
With over 1,500 approved molecules, testing all combinations *in-vivo* or *in-vitro* is unfeasible due to cost and time constraints. This framework implements a layered computational architecture to evaluate candidate drug pairs using molecular structure, protein-protein interactome networks, and phenotypic data.

---

## 2. System Architecture & Modality Pipeline

The framework is organized into four sequential tiers to isolate specific biological signals, moving from localized molecular descriptors to global graph-based representations:

```mermaid
graph TD
    A["Raw Ingestion Ingest SQL dumps & TSV files"] --> B["ETL Pipeline Load drugs, targets, PPI, & side effects"]
    B --> C["Feature Extraction & Processing Vectorization & sparse matrices"]
    
    subgraph Tiers ["Multi-Tier Modeling Architecture"]
        C --> T1["Tier 1: Vector Similarity Chemical Tanimoto & Phenotypic Jaccard"]
        T1 --> T2["Tier 2: Homogeneous PPI Network RWR embedding generation"]
        T2 --> T3["Tier 3: HIN Meta-Paths D-P-P-D Genomic & D-S-D Phenotypic"]
        T3 --> T4["Tier 4: Deep GNN Attention Dynamic Modality Fusion (HAN)"]
    end
    
    T4 --> E["Clinical Validation Stratified 5-Fold CV & Asymmetric Evaluation"]
```

---

## 3. Tier-by-Tier Mathematical Formulations

### Tier 1: Vector Similarity (Linear Space Models)
Tier 1 represents baseline models that analyze drug features independently using vector comparisons:
*   **Chemical Modality**: Molecules are represented as 2048-bit binary Morgan fingerprints (radius=2) generated from SMILES strings using RDKit. Similarity is calculated using the **Tanimoto coefficient**:
    $$T(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{\sum (A_i \land B_i)}{\sum (A_i \lor B_i)}$$
*   **Phenotypic Modality**: Uses clinical side-effect profiles (adverse drug reactions mapped from MedDRA/SIDER). Overlap is computed using the **Jaccard index**.
*   **Vectorized Computation**: To optimize execution, calculations are computed in bulk using SciPy Compressed Sparse Row (CSR) matrices. This limits operations to non-zero indices, reducing memory usage by 97%.

### Tier 2: Homogeneous Network Models (PPI Interactome)
Instead of treating drugs as isolated vectors, Tier 2 projects target proteins onto the human Protein-Protein Interaction (PPI) network (STRING v12 database).
*   **Random Walk with Restart (RWR)**: Simulates a random walker starting at the drug's target proteins to capture neighborhood topology:
    $$p^{(t+1)} = (1 - r) W p^{(t)} + r p^{(0)}$$
    Where $W$ is the column-normalized adjacency transition matrix, $p^{(0)}$ is the initial seed vector (probability mass on targets), and $r = 0.10$ is the restart probability.
*   **Embedding Extraction**: The steady-state probability vector $p^{(\infty)}$ represents the drug's "biological footprint". Similarities between drug embeddings are evaluated using **Cosine Similarity**:
    $$\text{Sim}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$

### Tier 3: Heterogeneous Information Networks (HIN)
Tier 3 constructs a heterogeneous graph containing multiple node types (Drugs, Proteins, Side Effects) and edge types (Drug-Target, Protein-Protein, Drug-SideEffect). We extract specific paths called **Meta-Paths**:
*   **Genomic Meta-Path ($D - P - P - D$)**: Drug $\rightarrow$ Target $\rightarrow$ Target $\rightarrow$ Drug.
*   **Phenotypic Meta-Path ($D - S - D$)**: Drug $\rightarrow$ Side Effect $\rightarrow$ Drug.
*   **The Sparsity Penalty**: Phenotypic paths have sniper-like precision (high Enrichment Factor) but suffer from 60%+ missing data in clinical registries, which collapses global AUROC.

### Tier 4: Deep Graph Neural Networks (GNN)
To combine the genomic and phenotypic modalities without introducing noise from missing data, Tier 4 implements a **Heterogeneous Attention Network (HAN)**:
1.  **Feature Encoding**: High-dimensional sparse inputs are projected into a dense $d$-dimensional space:
    $$h_d = \text{ReLU}(W_e x + b)$$
2.  **Modality Attention Mechanism**: The model dynamically learns attention weights ($\alpha_{genomic}, \alpha_{pheno}$) to weight the genomic and phenotypic paths for each drug:
    $$\alpha_m = \frac{\exp(\text{LeakyReLU}(q^T [h_m \| \theta_m]))}{\sum_{k} \exp(\text{LeakyReLU}(q^T [h_k \| \theta_k]))}$$
3.  **Learnable Null Embeddings**: Unmapped side-effect profiles are represented as a learnable null vector rather than being chemically imputed. The attention mechanism learns to assign $\alpha_{pheno} \approx 0$ for these cases, routing information flow entirely through the genomic path.
4.  **DDI Classifier**: The fused representations of a drug pair ($z_i, z_j$) are concatenated and passed to a multi-layer perceptron (MLP) with a Sigmoid classifier:
    $$\hat{y}_{ij} = \text{Sigmoid}(\text{MLP}([z_i \| z_j]))$$

---

## 4. Database Schema & Ingestion

The framework stores relational biological data in a PostgreSQL database using the following schema:

```sql
-- 1. Main Drug Table
CREATE TABLE drugs (
    id SERIAL PRIMARY KEY,
    external_id TEXT UNIQUE, -- DrugCentral ID
    generic_name TEXT,
    smiles TEXT,
    inchikey TEXT,
    source TEXT
);

-- 2. Drug-Drug Interactions
CREATE TABLE drug_interactions (
    id SERIAL PRIMARY KEY,
    drug_a_id INT REFERENCES drugs(id),
    drug_b_id INT REFERENCES drugs(id),
    description TEXT,
    risk_level TEXT,
    source_id TEXT
);

-- 3. Targets (Proteins)
CREATE TABLE drug_targets (
    id SERIAL PRIMARY KEY,
    drug_id INT REFERENCES drugs(id),
    target_name TEXT,
    target_uniprot_id TEXT,
    action_type TEXT
);

-- 4. Protein-Protein Interactions (PPI)
CREATE TABLE protein_interactions (
    id SERIAL PRIMARY KEY,
    protein_a_uniprot TEXT,
    protein_b_uniprot TEXT,
    combined_score INT
);
```

---

## 5. Benchmarking & Validation Results

> [!IMPORTANT]
> **These are the results as originally reported.** A later check for shortcut learning showed that they overstate what the models learned, and a stricter test gives a clearer picture. See [Re-testing the results](#re-testing-the-results) below and the full write-up in [docs/tier4-strict-test-findings.md](docs/tier4-strict-test-findings.md).

### Results as originally reported

Tiers 1–3 were scored with five negative-resampling seeds at a 1:10 ratio (1 documented DDI to 10 negative pairs). Tier 4 was trained in 5 stratified pair-level folds at a 1:1 ratio.

| Tier | Model Configuration | AUPR | AUROC | EF@1% |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | Chemical Only (Tanimoto) | $0.1142 \pm 0.0004$ | $0.5848 \pm 0.0011$ | $1.36 \pm 0.01$ |
| **Tier 1** | Phenotypic Only (Jaccard) | $0.3691 \pm 0.0045$ | $0.5917 \pm 0.0003$ | $7.53 \pm 0.07$ |
| **Tier 1** | Advanced Fusion (Linear $w_{pheno}=1.0$) | $0.1445 \pm 0.0004$ | $0.6194 \pm 0.0010$ | $3.00 \pm 0.04$ |
| **Tier 2** | Global Homogeneous PPI ($r=0.10$) | $0.4019 \pm 0.0019$ | $0.7851 \pm 0.0002$ | $7.33 \pm 0.08$ |
| **Tier 3** | Genomic Meta-Path ($D - P - P - D$) | $0.3987 \pm 0.0028$ | $0.7901 \pm 0.0004$ | $6.32 \pm 0.10$ |
| **Tier 3** | Phenotypic Meta-Path ($D - S - D$)* | $0.3704 \pm 0.0045$ | $0.5915 \pm 0.0003$ | **$7.85 \pm 0.14$** |
| **Tier 4** | Local GNN (Convergence Ceiling)** | Forced Stop | $0.5061$ | - |
| **Tier 4** | **DrugSafetyHAN — WSL2/CUDA (5-fold CV)** | **$0.8945 \pm 0.0072$** | **$0.9114 \pm 0.0055$** | $1.83 \pm 0.07$ |

> [!NOTE]
> * **Sparsity Paradox**: The phenotypic path ($D-S-D$) yields the highest surgical accuracy (EF@1% = 7.85) for drugs with complete SIDER side-effect annotation, but drops global AUROC to 0.59 due to missing entries.
>
> ** **Local Convergence Ceiling**: Local training was restricted to 30 epochs and a batch size of 128 to avoid running out of memory, and stalled at AUROC ≈ 0.506. This is the Tier 4 status in the published paper. The 0.9114 row comes from a later WSL2/CUDA run reported in the thesis. The re-test below shows that 0.9114 does not measure learned interactions.

### Re-testing the results

In October 2026, before presenting this work, I tested whether the models had learned real drug-interaction signal or a shortcut in the data. The check found three things, and led to a stricter test and a fixed Tier 4 model.

**1. The Tier 4 score of 0.9114 came from a shortcut in the test data.** Each negative pair was built by keeping a real pair's first drug and swapping the second for a similar drug. Every real second drug appears in documented interactions, but only about 35% of the swapped-in drugs do. So "is the second drug a known interacting drug?" gives the answer away:

| Check (original negatives, 1:1) | AUROC |
| :--- | :---: |
| Tier 4 as trained, re-run | 0.915 |
| Same model, each test pair scored in reverse order | **0.508** |
| No model: how often the second drug appears in training pairs | **0.917** |

A rule that learns nothing matches the model, and the model collapses to chance when the two drugs are swapped.

**2. A stricter test.** I rebuilt the negatives so the shortcut is gone: swapped-in drugs are themselves documented interactors with a similar number of partners, and every pair is in random order (1:1, 13,962 pairs, 5 folds). Popularity-only baselines score 0.49–0.51 on it.

| Method | AUROC, as reported | AUROC, strict test |
| :--- | :---: | :---: |
| Tier 1 fusion | 0.6194 | 0.523 |
| Tier 2 PPI random walk | 0.7851 | 0.492 |
| Tier 3 D-P-P-D meta-path | 0.7901 | 0.491 |
| Tier 4 as reported in the thesis | 0.9114 | 0.588 |
| **Tier 4, order-free pair encoder, 100 epochs** | — | **0.718 ± 0.017** |
| Reference: Vilar-style method (Vilar et al. 2012) | — | 0.821 |
| Reference: target neighbours | — | 0.765 |

The test is not impossibly hard: simple methods that compare one drug with the other drug's known partners reach 0.77–0.82. Tiers 1–3 fail because they only compare the two drugs directly. A fixed Tier 4, whose score no longer depends on the order of the two drugs, carries real signal (0.718), but it still falls short of the simple Vilar-style method. Without an ablation, the gain can't be credited to attention specifically.

**3. Tiers 2 and 3 do not reproduce.** With the current feature files on the original 1:10 negatives they give 0.617 and 0.590, not 0.7851 and 0.7901. The code has changed since those runs (for example, the network's degree exponent is now −1.2, not −1.0).

The scripts, results files and the commands to re-run them are in [docs/tier4-strict-test-findings.md](docs/tier4-strict-test-findings.md) and [`outputs/`](outputs/).

---

## 6. Execution Manual

> Setting up on a new computer? Follow [SETUP.md](SETUP.md). It covers copying the data from a working machine, the full rebuild, and a 20-second check that results reproduce.

### Local Installation & Environment Setup
1.  Clone the repository and navigate to the project directory:
    ```bash
    git clone https://github.com/SimonaAndreeva/Medical-Safety-Assistant-.git
    cd Medical-Safety-Assistant-
    ```
2.  Set up the virtual environment:
    ```bash
    python -m venv .venv
    .\.venv\Scripts\activate
    pip install -r requirements.txt
    ```

### Database Initialization
1.  Ensure Docker is running on your system.
2.  Extract and place the raw `drugcentral.sql.gz` file under [data/raw/](data/raw/).
3.  Start the Postgres databases:
    ```bash
    docker-compose up -d
    ```
4.  Execute the ETL pipelines:
    ```bash
    $env:PYTHONPATH="."
    python src/etl/load_drugs.py
    python src/etl/load_targets.py
    python src/etl/load_ppi.py
    ```

### Running Validation Tests
To run unit tests and verify the similarity computations, execute the following commands:
```bash
# Enable UTF-8 encoding for console logging
$env:PYTHONIOENCODING="utf-8"

# 1. Run similarity unit tests
python tests/test_similarity_unit.py

# 2. Test chemical similarity extraction
python tests/test_chemical.py

# 3. Test PPI network similarity
python tests/test_network.py

# 4. Verify advanced data fusion pipelines
python src/pipelines/test_fusion_model.py
```

### Running Interactive Similarity Search
Run the command-line interface to search for similar drugs based on structure (Tiers 1) or target interactome path similarity (Tier 2):
```bash
python main.py
```
*Example input:* `sildenafil` or `ibuprofen`.
