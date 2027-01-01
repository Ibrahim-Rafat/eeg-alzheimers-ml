"""Main entry point to run the full EEG Alzheimer's ML pipeline end-to-end.

Usage:
    python run_pipeline.py
"""

from pathlib import Path
import pandas as pd

from src.data import extract_window_features, load_raw_dataset
from src.eda import run_eda
from src.train_eval import (
    evaluate_honest_group_cv,
    evaluate_naive_raw_split,
    plot_results,
)

OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading raw EEG dataset...")
    df = load_raw_dataset()

    print("2/4 Running EDA and saving plots...")
    eda_stats = run_eda(df, FIG_DIR)
    print(
        f"    Rows: {eda_stats['n_rows']:,} | Channels: {eda_stats['n_channels']} | "
        f"Missing: {eda_stats['missing_values']} | Contiguous Segments: {eda_stats['n_segments']}"
    )
    print(
        f"    Fp1 Autocorrelation -> Lag-1: {eda_stats['fp1_lag1_autocorr']:.4f}, "
        f"Lag-100: {eda_stats['fp1_lag100_autocorr']:.4f}"
    )

    print("3/4 Extracting 10-second window features (FFT band powers + std)...")
    X, y, groups = extract_window_features(df)
    print(f"    Extracted {len(X)} windows with {X.shape[1]} features across {groups.nunique()} segments.")

    print("4/4 Training & comparing 3 models (Naive Random Split vs. Leakage-Safe Group CV)...")
    naive_rows = evaluate_naive_raw_split(df)
    honest_rows, oof_results = evaluate_honest_group_cv(X, y, groups)

    metrics_df = pd.DataFrame(naive_rows + honest_rows)
    metrics_path = OUTPUT_DIR / "metrics_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)

    plot_results(metrics_df, oof_results, X, y, groups, FIG_DIR)

    print("\n=== Model Comparison Summary ===")
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved metrics table to: {metrics_path}")
    print(f"Saved 6 plots to:       {FIG_DIR}/")


if __name__ == "__main__":
    main()
