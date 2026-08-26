# SIH 2026 Submission Package (`submission/`)

**Problem Statement #26120:** Digital Twin for Well-to-Surface Optimization of CSS and SRP Operations for Heavy Oil Wells of Baghewala Field.

---

## Package Contents

1. [`notebook/FINAL_SUBMISSION_NOTEBOOK.ipynb`](file:///c:/Users/Harish/SIH/submission/notebook/FINAL_SUBMISSION_NOTEBOOK.ipynb): Complete Google Colab / Local execution harness demonstrating environment setup, calibration anchors, multi-cycle CSS simulation, visualization, benchmark evaluation, and test runner execution.
2. [`dataset/`](file:///c:/Users/Harish/SIH/submission/dataset/): Standalone dataset folder containing:
   - `synthetic_css_dataset.csv`
   - `train.csv`
   - `validation.csv`
   - `test.csv`
   - `baghewala_reported_values.csv`
3. [`SIH_thermal_reservoir_prototype.zip`](file:///c:/Users/Harish/SIH/submission/SIH_thermal_reservoir_prototype.zip): Zip archive containing the notebook and dataset folder as requested for evaluation.

---

## How to Execute the Submission Notebook

### Option A: Google Colab
1. Upload `FINAL_SUBMISSION_NOTEBOOK.ipynb` to Google Colab.
2. Run all cells sequentially. The notebook automatically clones or resolves the repository path and executes setup cleanly.

### Option B: Local Execution
```bash
cd SIH
pip install -r requirements.txt
pip install -e thermal_reservoir_model/
jupyter notebook submission/notebook/FINAL_SUBMISSION_NOTEBOOK.ipynb
```
