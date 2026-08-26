# Submission Dataset Folder (`submission/dataset/`)

This directory contains the standalone dataset files required for evaluation of the submission notebook `FINAL_SUBMISSION_NOTEBOOK.ipynb`.

---

## Datasets Included

1. `synthetic_css_dataset.csv`: Stage A minimal synthetic dataset (300 scenarios, 3,900 landmark rows).
2. `train.csv`: 70% scenario-level train split (210 scenarios, 2,730 rows).
3. `validation.csv`: 15% scenario-level validation split (45 scenarios, 585 rows).
4. `test.csv`: 15% scenario-level held-out test split (45 scenarios, 585 rows).
5. `baghewala_reported_values.csv`: Baghewala static reservoir anchors ($41^\circ\text{C}$ BHT, $1600\,\text{psi}$ pressure, $14\,\text{m}$ net pay, $22\%$ porosity, $18^\circ\text{API}$ crude, $13,000\,\text{cP}$ @ $50^\circ\text{C}$).

---

## Provenance Notice

The synthetic dataset files (`synthetic_css_dataset.csv`, `train.csv`, `validation.csv`, `test.csv`) were generated using the Stage A CSS Thermal Engine via 11-dimensional Latin Hypercube Sampling (LHS, seed=2026). They serve as prototype validation data for residual model architecture testing.
