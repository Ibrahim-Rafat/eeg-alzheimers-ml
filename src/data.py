"""Data loading, segment detection, and EEG window feature extraction.

This module handles:
1. Downloading/locating the Kaggle EEG Alzheimer's dataset (`AD_all_patients.csv`).
2. Identifying contiguous recording segments so we can prevent temporal data leakage.
3. Transforming raw EEG time-series rows into 10-second windows (1,280 samples)
   with clinically meaningful frequency-band features (Delta, Theta, Alpha, Beta).
"""

from pathlib import Path
import kagglehub
import numpy as np
import pandas as pd

DATASET_SLUG = "ucimachinelearning/eeg-alzheimers-dataset"
CSV_FILENAME = "AD_all_patients.csv"

# 16 standard 10-20 scalp EEG electrodes present in the dataset
EEG_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4",
]
TARGET_COL = "status"

# Every contiguous segment length in this dataset is an exact multiple of 1,280 samples
# (10 seconds at a 128 Hz sampling rate -> 848,640 / 1,280 = 663 clean windows).
WINDOW_SIZE = 1280
SAMPLING_RATE_HZ = 128.0

# Standard clinical EEG frequency bands (Hz)
FREQ_BANDS = {
    "delta": (0.5, 4.0),   # Deep sleep / slow waves (often elevated in Alzheimer's)
    "theta": (4.0, 8.0),   # Drowsiness / cognitive slowing (often elevated in Alzheimer's)
    "alpha": (8.0, 13.0),  # Relaxed wakefulness (often reduced in Alzheimer's)
    "beta": (13.0, 30.0),  # Active thinking / alertness
}


def load_raw_dataset(local_csv_path: str | None = None) -> pd.DataFrame:
    """Load the raw EEG CSV, downloading from Kaggle automatically if needed."""
    if local_csv_path is not None:
        csv_path = Path(local_csv_path)
    else:
        dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
        csv_path = dataset_dir / CSV_FILENAME

    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}")

    df = pd.read_csv(csv_path)

    # Identify contiguous blocks of the same target label.
    # Because there is no explicit patient_id column, grouping by contiguous
    # segments is the cleanest way to prevent adjacent timestamps from leaking
    # across train and test sets.
    df["segment_id"] = (df[TARGET_COL] != df[TARGET_COL].shift()).cumsum()
    return df


def extract_window_features(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    fs: float = SAMPLING_RATE_HZ,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Convert raw EEG samples into per-window features (FFT band powers + std).

    Why we do this:
    - Raw single-sample voltages are noisy and carry person-specific DC offsets.
    - Splitting into fixed 10-second windows, removing the DC offset (mean), and
      computing relative power in Delta/Theta/Alpha/Beta bands captures the actual
      brainwave rhythms linked to Alzheimer's disease.

    Returns:
        X: DataFrame of shape (n_windows, 80) -> 5 features x 16 channels
        y: Series of binary labels (0 = Control, 1 = Alzheimer's)
        groups: Series of segment_ids for leakage-safe GroupKFold splitting
    """
    n_windows = len(df) // window_size
    trimmed = df.iloc[: n_windows * window_size]

    # Reshape into (n_windows, window_size, n_channels)
    signals = trimmed[EEG_CHANNELS].to_numpy().reshape(n_windows, window_size, len(EEG_CHANNELS))
    y = pd.Series(
        trimmed[TARGET_COL].to_numpy().reshape(n_windows, window_size)[:, 0],
        name=TARGET_COL,
    )
    groups = pd.Series(
        trimmed["segment_id"].to_numpy().reshape(n_windows, window_size)[:, 0],
        name="segment_id",
    )

    # 1. Remove per-window DC offset (mean voltage) so models don't overfit baseline drift
    signals_centered = signals - signals.mean(axis=1, keepdims=True)

    # 2. Compute Power Spectral Density (PSD) using Fast Fourier Transform (FFT)
    freqs = np.fft.rfftfreq(window_size, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(signals_centered, axis=1)) ** 2

    # Total power in the 0.5-45 Hz EEG range (for normalizing into relative band power)
    valid_mask = (freqs >= 0.5) & (freqs <= 45.0)
    total_power = psd[:, valid_mask, :].sum(axis=1) + 1e-12

    features = {}
    for ch_idx, ch_name in enumerate(EEG_CHANNELS):
        # Time-domain spread (amplitude variability)
        features[f"{ch_name}_std"] = signals_centered[:, :, ch_idx].std(axis=1)

        # Frequency-domain relative band powers (Delta, Theta, Alpha, Beta)
        for band_name, (low_hz, high_hz) in FREQ_BANDS.items():
            band_mask = (freqs >= low_hz) & (freqs < high_hz)
            band_power = psd[:, band_mask, ch_idx].sum(axis=1)
            features[f"{ch_name}_{band_name}_rel"] = band_power / total_power[:, ch_idx]

    X = pd.DataFrame(features)
    return X, y, groups
