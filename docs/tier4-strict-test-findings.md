# Tier 4 and the strict test: findings

October 2026. These checks were run for the CSECS 2026 talk. They change how the Tier 4 result should be read.

## 1. The 0.9114 headline came from a shortcut

`evaluate_gnn_kfold.py` builds each negative (a, c) the same way: keep the positive pair's first drug a, and swap its partner b for a drug c matched on ATC class and target count. Only about 35% of those swapped drugs c ever appear in a documented pair. Every real partner b does (100%). So "is the second drug documented?" gives the answer away.

| Check (original negatives, 1:1) | AUROC |
|---|---|
| Tier 4 as trained, re-run on CPU | 0.915 (reported 0.9114) |
| Same model, every test pair scored in reverse order, f(b, a) | **0.508** |
| No model: how often the second drug appears in training positives | **0.917** |

The model depends entirely on pair order and matches a rule that learns nothing.
Script: `src/evaluation/analyze_tier4_attention.py` → `outputs/tier4_attention_symmetry.json`.

## 2. The strict test

`src/evaluation/evaluate_gnn_kfold_matched.py` builds the negatives differently:
- the partner c is drawn from drugs that do appear in documented pairs;
- c has a number of documented partners within 20% of b's (same ATC class preferred);
- every pair is put in random order;
- 1:1, 13,962 pairs, 5 stratified folds, seed 42.

On these negatives, four no-learning popularity baselines score 0.49–0.51.

## 3. All tiers on the strict test

AUROC, mean over 5 folds:

| Method | Original negatives (as published) | Strict test |
|---|---|---|
| Tier 1 fusion (chemical 0.539, side effects 0.522) | 0.6194 | 0.523 |
| Tier 2 PPI random walk | 0.7851 | 0.492 |
| Tier 3 D-P-P-D (D-S-D 0.501) | 0.7901 | 0.491 |
| Tier 4 as published (concatenated pair, 30 epochs) | 0.9114 | 0.588 |
| **Tier 4, order-free pair encoder, 100 epochs** | — | **0.718 ± 0.017** (AUPR 0.700, EF@1% 1.73) |
| Positive control: Vilar-style (Vilar et al. 2012) | — | 0.821 |
| Positive control: target neighbours | — | 0.765 |
| Positive control: shared targets | — | 0.540 |

The order-free encoder feeds the classifier [z_a + z_b ; z_a ⊙ z_b] instead of [z_a ; z_b], so f(a, b) = f(b, a).

How to read this:
- **The test is not too strict.** Methods that compare one drug with the other drug's known partners score 0.77–0.82.
- **Tiers 1–3 fail** because they compare the two drugs directly.
- **The trained Tier 4 carries real signal** (0.72), but it is still below the simple Vilar-style method.
- **What carries the 0.72 is not established.** There is no ablation without attention, so the result can't be credited to attention specifically. The 100 epochs were not tuned on a held-out set.

Scripts:
- `src/evaluation/evaluate_tiers_matched.py` → `outputs/tiers_matched_negatives.json`
- `src/evaluation/tier4_fix_and_controls.py` → `outputs/tier4_fix_and_controls.json`

## 4. What attention learns

These are the weights of the presented model (fold 1), in `outputs/tier4_attention_by_group.json`, made by `src/evaluation/tier4_attention_by_group.py`. α_protein is the share of trust on the protein route:

| Side-effect data | Drugs | α_protein |
|---|---|---|
| Real SIDER record | 631 | 0.52 |
| ATC-class average | 2,122 | 0.52 |
| None (learned null vector) | 1,557 | 0.90 |

The weights barely vary within a group. Real records and class averages get the same weight, so the model doesn't distinguish them. 1,247 of the 1,557 no-record drugs have no protein footprint either, so the 0.90 is a learned default, not evidence-based weighting.

## 5. Open caveats

- **Tiers 2 and 3 don't reproduce.** With the current feature files on the original 1:10 negatives they give 0.617 and 0.590, not the published 0.7851 and 0.7901. "Does the pair have a score at all?" alone gives 0.593 and 0.58.
- **The saved model is not the reported one.** `data/processed/models/drug_safety_han.pth` comes from an older setup (pheno dim 2048, 248,129 parameters).
- **The paper and the thesis disagree on Tier 4.** The paper reports no final Tier 4 number (the 30-epoch CPU run stalled at ≈ 0.506). The thesis reports 0.9114 from the later CUDA run.

## Re-running

Run from the repository root, with the database up. The second command reads the first one's output.

```bash
python -m src.evaluation.evaluate_gnn_kfold_matched
python -m src.evaluation.evaluate_tiers_matched
python -m src.evaluation.tier4_fix_and_controls
python -m src.evaluation.tier4_attention_by_group
python -m src.evaluation.analyze_tier4_attention
```

The Tier 4 runs train 5 folds on CPU. Expect tens of minutes each, and longer at 100 epochs.
