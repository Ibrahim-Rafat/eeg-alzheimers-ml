"""Model training, leakage comparison, evaluation, and plotting.

Compares 3 easy-to-understand scikit-learn models:
1. Logistic Regression (linear baseline, with StandardScaler inside a Pipeline)
2. Random Forest (bagged decision trees)
3. HistGradientBoosting (fast LightGBM-style gradient boosted trees)

Across 2 evaluation setups:
- Setup A (Naive Random Split on Raw Rows): Demonstrates how temporal leakage
  artificially inflates scores to ~99%+.
- Setup B (Leakage-Safe 5-Fold StratifiedGroupKFold on Windowed FFT+Std Features):
  Holds out entire recording segments so test data has zero temporal overlap.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import EEG_CHANNELS, TARGET_COL

sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42


def get_models() -> dict:
    """Return the 3 models to compare."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_naive_raw_split(df: pd.DataFrame, sample_size: int = 100_000) -> list[dict]:
    """Run a naive random 80/20 split on raw rows to demonstrate temporal leakage."""
    sub = df.sample(n=min(sample_size, len(df)), random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        sub[EEG_CHANNELS],
        sub[TARGET_COL],
        test_size=0.2,
        stratify=sub[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    rows = []
    for name, model in get_models().items():
        m = clone(model)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        y_prob = m.predict_proba(X_test)[:, 1]
        rows.append({
            "Setup": "Naive Random Split (Raw)",
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
        })
    return rows


def evaluate_honest_group_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> tuple[list[dict], dict]:
    """Run leakage-safe StratifiedGroupKFold CV on windowed EEG features.

    Returns:
        rows: list of metric dicts (mean across folds)
        oof_results: out-of-fold predictions & probabilities for ROC/confusion plots
    """
    cv = StratifiedGroupKFold(n_splits=n_splits)
    rows = []
    oof_results = {}

    for name, model in get_models().items():
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)
        fold_metrics = []

        for train_idx, test_idx in cv.split(X, y, groups):
            m = clone(model)
            m.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = m.predict(X.iloc[test_idx])
            prob = m.predict_proba(X.iloc[test_idx])[:, 1]

            oof_pred[test_idx] = pred
            oof_prob[test_idx] = prob
            fold_metrics.append({
                "Accuracy": accuracy_score(y.iloc[test_idx], pred),
                "Precision": precision_score(y.iloc[test_idx], pred, zero_division=0),
                "Recall": recall_score(y.iloc[test_idx], pred, zero_division=0),
                "F1": f1_score(y.iloc[test_idx], pred, zero_division=0),
                "ROC_AUC": roc_auc_score(y.iloc[test_idx], prob),
            })

        fold_df = pd.DataFrame(fold_metrics)
        rows.append({
            "Setup": "Group CV (Windowed FFT+Std)",
            "Model": name,
            "Accuracy": fold_df["Accuracy"].mean(),
            "Precision": fold_df["Precision"].mean(),
            "Recall": fold_df["Recall"].mean(),
            "F1": fold_df["F1"].mean(),
            "ROC_AUC": fold_df["ROC_AUC"].mean(),
        })
        oof_results[name] = {"y_true": y.to_numpy(), "y_pred": oof_pred, "y_prob": oof_prob}

    return rows, oof_results


def plot_results(
    metrics_df: pd.DataFrame,
    oof_results: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    fig_dir: Path,
) -> None:
    """Save clean comparison, ROC, confusion matrix, and feature importance plots."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Plot 3: Naive Split vs Leakage-Safe Group CV ---
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=metrics_df,
        x="Model",
        y="ROC_AUC",
        hue="Setup",
        palette=["#C44E52", "#4C72B0"],
        ax=ax,
    )
    ax.set_title("Data Leakage Impact: Naive Random Split vs. Leakage-Safe Group CV")
    ax.set_ylabel("ROC-AUC Score")
    ax.set_ylim(0, 1.12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    ax.legend(title="Evaluation Setup", loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "03_naive_vs_honest_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 4: Out-of-Fold ROC Curves (Leakage-Safe Group CV) ---
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, res in oof_results.items():
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        auc = roc_auc_score(res["y_true"], res["y_prob"])
        ax.plot(fpr, tpr, linewidth=2.2, label=f"{name} (OOF AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance (AUC = 0.500)")
    ax.set_title("ROC Curves — Leakage-Safe 5-Fold Group CV")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "04_roc_curves_group_cv.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 5: Confusion Matrices (Out-of-Fold Group CV) ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (name, res) in zip(axes, oof_results.items()):
        cm = confusion_matrix(res["y_true"], res["y_pred"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Control", "AD"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
        ax.grid(False)
    fig.suptitle("Confusion Matrices — Leakage-Safe 5-Fold Group CV (Out-of-Fold)", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "05_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 6: Top 15 Most Important Features (Best Model: Logistic Regression Permutation Importance) ---
    # Compute permutation importance across the 5 group folds so importance is also leakage-safe
    cv = StratifiedGroupKFold(n_splits=5)
    best_model = get_models()["Logistic Regression"]
    importances = np.zeros(X.shape[1])
    for train_idx, test_idx in cv.split(X, y, groups):
        m = clone(best_model)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        perm = permutation_importance(
            m,
            X.iloc[test_idx],
            y.iloc[test_idx],
            scoring="roc_auc",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        importances += perm.importances_mean / 5.0

    imp_series = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=imp_series.values, y=imp_series.index, color="#4C72B0", ax=ax)
    ax.set_title("Top 15 EEG Features (Permutation Importance on Held-Out Segments)")
    ax.set_xlabel("Mean Drop in ROC-AUC When Feature Is Shuffled")
    ax.set_ylabel("EEG Channel & Frequency Band")
    plt.tight_layout()
    plt.savefig(fig_dir / "06_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
