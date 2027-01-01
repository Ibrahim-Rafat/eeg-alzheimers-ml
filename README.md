# Alzheimer's Disease Classification from EEG Signals

A clean, reproducible machine learning pipeline that predicts Alzheimer's disease (`status = 1`) vs. healthy controls (`status = 0`) from 16-channel scalp EEG recordings using the [UCI / Kaggle EEG Alzheimer's Dataset](https://www.kaggle.com/datasets/ucimachinelearning/eeg-alzheimers-dataset).

Instead of just fitting models to raw rows and reporting an inflated accuracy, this project focuses on **three practical ML principles**:
1. **Catching temporal data leakage** — proving why a naive random `train_test_split` gives a misleading **99.2% accuracy / 1.000 ROC-AUC**, and fixing it with segment-grouped cross-validation (`StratifiedGroupKFold`).
2. **Domain-informed feature engineering** — transforming raw EEG voltages into 10-second windows and extracting relative frequency-band powers (**Delta, Theta, Alpha, Beta**) via FFT.
3. **Fair model comparison** — benchmarking **Logistic Regression**, **Random Forest**, and **HistGradientBoosting** using medical-appropriate metrics (ROC-AUC, F1, Precision, Recall, Confusion Matrices).

---

## Key Findings

### 1. Why a Naive Split Fails (Temporal Data Leakage)
The dataset contains **848,640 rows** across 16 EEG electrodes (`Fp1`–`P4`) with **no missing values** and **no explicit patient ID column**. Inspection reveals:
- Adjacent rows have a **lag-1 autocorrelation of 0.9950** (and **0.9859** even 100 samples apart).
- The target column forms **18 contiguous recording segments**, each an exact multiple of 1,280 samples (10-second epochs at 128 Hz, giving **663 clean windows**).
- A standard random 80/20 split scatters adjacent milliseconds from the same recording into both train and test sets, letting tree models memorize near-duplicate timepoints (**0.999–1.000 ROC-AUC**).

![Class Distribution and Segments](outputs/figures/01_class_and_segments.png)
![Autocorrelation Leakage](outputs/figures/02_autocorrelation_leakage.png)

### 2. Model Comparison: Naive Split vs. Leakage-Safe 5-Fold Group CV

By grouping windows by contiguous recording segment (`StratifiedGroupKFold`, 5 folds), removing per-window DC offset, and extracting relative EEG frequency-band powers (`delta`, `theta`, `alpha`, `beta`) + signal standard deviation (80 features total), we get an honest evaluation of generalization to unseen recording segments:

| Evaluation Setup | Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Random Split (Raw Rows) | Logistic Regression | 0.842 | 0.860 | 0.883 | 0.871 | 0.907 |
| Naive Random Split (Raw Rows) | Random Forest | 0.981 | 0.989 | 0.981 | 0.985 | 0.999 |
| Naive Random Split (Raw Rows) | HistGradientBoosting | 0.992 | 0.993 | 0.993 | 0.993 | 1.000 |
| **Group CV (Windowed FFT+Std)** | **Logistic Regression** | **0.770** | **0.831** | **0.827** | **0.795** | **0.871** |
| **Group CV (Windowed FFT+Std)** | **Random Forest** | 0.738 | 0.835 | 0.745 | 0.761 | 0.863 |
| **Group CV (Windowed FFT+Std)** | **HistGradientBoosting** | 0.740 | 0.817 | 0.749 | 0.759 | 0.795 |

**Takeaway:** On leakage-safe grouped evaluation (663 epochs across 18 segments), a regularized **Logistic Regression** pipeline (`StandardScaler` + L2 regularization) achieves the strongest generalization (**0.871 ROC-AUC, 0.795 F1, 0.827 Recall**), outperforming deeper tree ensembles that more easily overfit segment-specific patterns.

![Naive vs Honest Comparison](outputs/figures/03_naive_vs_honest_comparison.png)
![ROC Curves](outputs/figures/04_roc_curves_group_cv.png)
![Confusion Matrices](outputs/figures/05_confusion_matrices.png)

### 3. Feature Interpretability
Using leakage-safe permutation importance on held-out segments, we inspect which EEG channels and frequency bands contribute most to predictions:

![Feature Importance](outputs/figures/06_feature_importance.png)

---

## Project Structure

```text
├── run_pipeline.py          # Single entry point: EDA -> Feature Extraction -> Training -> Plots
├── requirements.txt         # Minimal pure-Python / scikit-learn dependencies
├── src/
│   ├── data.py              # Kaggle download, segment detection, 10s window FFT+Std features
│   ├── eda.py               # Class balance, segment structure, and autocorrelation plots
│   └── train_eval.py        # Naive vs. Group CV evaluation, metrics table, and visual plots
└── outputs/
    ├── metrics_summary.csv  # Saved comparison metrics
    └── figures/             # 6 publication-ready PNG figures
```

---

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py
```

The script automatically downloads `AD_all_patients.csv` via `kagglehub`, runs EDA, extracts windowed frequency features, evaluates all 3 models, and regenerates `outputs/metrics_summary.csv` and all 6 plots in ~20 seconds.

---

## Limitations & Future Work
- **No explicit subject IDs:** Grouping by the 18 contiguous label segments eliminates adjacent-timestamp leakage, though if multiple non-adjacent segments belong to the same patient, true leave-one-subject-out (LOSO) validation could be slightly stricter.
- **Next steps:** Add cross-channel coherence/connectivity features, test a lightweight 1D-CNN on raw windows using the same `StratifiedGroupKFold` split, and calibrate decision thresholds to prioritize high recall for clinical screening.
