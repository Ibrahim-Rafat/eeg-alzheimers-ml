"""Exploratory Data Analysis (EDA) plots for the EEG Alzheimer's dataset."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data import EEG_CHANNELS, TARGET_COL

sns.set_theme(style="whitegrid", context="notebook")


def run_eda(df: pd.DataFrame, fig_dir: Path) -> dict:
    """Generate EDA plots and return key dataset summary statistics."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Basic dataset stats
    class_counts = df[TARGET_COL].value_counts().sort_index()
    n_segments = df["segment_id"].nunique()
    lag1_autocorr = float(df["Fp1"].autocorr(lag=1))
    lag100_autocorr = float(df["Fp1"].autocorr(lag=100))

    # --- Plot 1: Class balance & contiguous segment lengths ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    labels = ["Control (0)", "Alzheimer's (1)"]
    colors = ["#4C72B0", "#DD8452"]
    bars = axes[0].bar(labels, [class_counts[0], class_counts[1]], color=colors, width=0.55)
    axes[0].set_title("Class Distribution (Raw Samples)")
    axes[0].set_ylabel("Number of Rows")
    for bar in bars:
        height = bar.get_height()
        pct = 100.0 * height / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            height + 10_000,
            f"{height:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_ylim(0, class_counts.max() * 1.18)

    seg_info = df.groupby("segment_id")[TARGET_COL].agg(["first", "count"]).reset_index()
    seg_colors = [colors[int(cls)] for cls in seg_info["first"]]
    axes[1].bar(seg_info["segment_id"], seg_info["count"] / 1280, color=seg_colors)
    axes[1].set_title(f"{n_segments} Contiguous Recording Segments")
    axes[1].set_xlabel("Segment ID (Order in CSV)")
    axes[1].set_ylabel("Length (10-second Epochs)")
    axes[1].set_xticks(seg_info["segment_id"])

    plt.tight_layout()
    plt.savefig(fig_dir / "01_class_and_segments.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 2: Proof of Temporal Autocorrelation (Why Naive Random Split Leaks) ---
    lags = [1, 2, 5, 10, 25, 50, 100, 250, 500]
    sample_channels = ["Fp1", "F3", "Cz", "P4"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ch in sample_channels:
        ac_vals = [df[ch].autocorr(lag=lag) for lag in lags]
        axes[0].plot(lags, ac_vals, marker="o", linewidth=2, label=ch)
    axes[0].set_title("Temporal Autocorrelation Across Lags")
    axes[0].set_xlabel("Lag (Samples apart)")
    axes[0].set_ylabel("Autocorrelation")
    axes[0].set_ylim(0.85, 1.01)
    axes[0].legend(title="Electrode")

    # Show a 2-second snippet of raw Fp1 signal to visually show smoothness
    snippet = df["Fp1"].iloc[:256]
    axes[1].plot(np.arange(len(snippet)) / 128.0, snippet.values, color="#4C72B0", linewidth=1.5)
    axes[1].set_title("2-Second Snippet of Raw Fp1 Signal (Smooth Time-Series)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Voltage (µV)")

    plt.tight_layout()
    plt.savefig(fig_dir / "02_autocorrelation_leakage.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "n_rows": len(df),
        "n_channels": len(EEG_CHANNELS),
        "missing_values": int(df.isnull().sum().sum()),
        "n_segments": int(n_segments),
        "class_0_count": int(class_counts[0]),
        "class_1_count": int(class_counts[1]),
        "fp1_lag1_autocorr": lag1_autocorr,
        "fp1_lag100_autocorr": lag100_autocorr,
    }
