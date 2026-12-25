"""Timestamp synchronization, filtering, dropout flags and complementary fusion."""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

def clean_and_sync(df, time_col, accel_col, speed_col=None, fs=100.0):
    d = df.copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d[accel_col] = pd.to_numeric(d[accel_col], errors="coerce")
    if speed_col and speed_col in d:
        d[speed_col] = pd.to_numeric(d[speed_col], errors="coerce")
    d = d.dropna(subset=[time_col]).sort_values(time_col)
    # Collapse duplicate timestamps, then resample onto a uniform grid.
    d = d.groupby(time_col, as_index=False).mean(numeric_only=True)
    if len(d) < 5:
        raise ValueError("Not enough valid timestamped samples (need at least 5).")
    t0, t1 = float(d[time_col].min()), float(d[time_col].max())
    grid = np.arange(t0, t1, 1.0/fs)
    if len(grid) < 5:
        raise ValueError("Recording is too short for selected sample rate.")
    out = pd.DataFrame({"time_s": grid})
    out["accel_raw"] = np.interp(grid, d[time_col], d[accel_col],
                                 left=np.nan, right=np.nan)
    # Interpolation fills short gaps; retain dropout flag from original time gaps.
    original_t = d[time_col].to_numpy()
    gaps = np.diff(original_t)
    median_dt = np.median(gaps[gaps > 0]) if np.any(gaps > 0) else 1/fs
    dropout_intervals = [(original_t[i], original_t[i+1]) for i,g in enumerate(gaps)
                         if g > max(3*median_dt, 3/fs)]
    out["dropout"] = False
    for a,b in dropout_intervals:
        out.loc[(out.time_s > a) & (out.time_s < b), "dropout"] = True
    out["accel_raw"] = out["accel_raw"].interpolate(limit_direction="both")
    # Remove gravity/bias using robust centering; input should ideally be vertical acceleration.
    x = out["accel_raw"].to_numpy()
    x = x - np.nanmedian(x)
    nyq = fs/2
    cutoff = min(20.0, nyq*0.8)
    if cutoff > 0:
        b,a = butter(3, cutoff/nyq, btype="low")
        x = filtfilt(b,a,x) if len(x) > 20 else x
    out["accel_filtered"] = x
    if speed_col and speed_col in d:
        out["speed_kmh"] = np.interp(grid, d[time_col], d[speed_col],
                                    left=np.nan, right=np.nan)
        out["speed_kmh"] = out["speed_kmh"].ffill().bfill()
    else:
        out["speed_kmh"] = 40.0
    return out

def fuse_accelerations(df, accel_columns, fs=100.0):
    """Simple inverse-variance weighted fusion of multiple synchronized channels."""
    if not accel_columns:
        return df["accel_filtered"].to_numpy(), np.zeros(len(df))
    matrix = df[accel_columns].apply(pd.to_numeric, errors="coerce")
    matrix = matrix.interpolate(limit_direction="both")
    variances = matrix.var().replace(0, np.nan).fillna(1.0)
    weights = (1.0/variances)
    weights = weights/weights.sum()
    fused = matrix.mul(weights, axis=1).sum(axis=1).to_numpy()
    disagreement = matrix.std(axis=1).fillna(0).to_numpy()
    return fused, disagreement
