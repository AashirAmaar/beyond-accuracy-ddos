"""Flow sequences for EXP12/EXP11 (experiments/EXP12_EXP11_transformer_da.md §2.1).

A flow is the ordered sequence of its window records; position = window_start - first window of the flow (as the
exemplar counts packet positions from the start of a biflow). Sequences are padded to L and masked. Each position keeps
the row index of its record in the record frame, so predictions map back to records and per-record metrics
(common.metrics, common.per_window) apply unchanged.

Feature transform (fitted on training flows only): log1p for counts, bytes and rates; delay and jitter in ms then
log1p; loss rates as they are; then standardisation.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

LOG = {"tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window", "tcp_goodput_mbps",
       "goodput_app_mbps", "app_rx_bytes_window", "rx_packets_window"}
MS = {"delay_seconds", "jitter_seconds", "delay_win_s", "jitter_win_s"}


def transform(df, features):
    X = np.empty((len(df), len(features)), dtype=np.float32)
    for j, f in enumerate(features):
        v = df[f].to_numpy(dtype=np.float64)
        if f in MS:
            v = np.log1p(np.maximum(v, 0) * 1000.0)
        elif f in LOG:
            v = np.log1p(np.maximum(v, 0))
        X[:, j] = v
    return X


def build(df, features, L=None):
    """df: record frame with scenario_id, flow_id, window_start, y (and the features).
    Returns dict with X [n, L, F] (untransformed->transformed, unscaled), mask [n, L], y [n, L], rec [n, L] (row index
    into df, -1 for padding), flow keys, flow label, config_group per flow."""
    d = df[["scenario_id", "flow_id", "window_start"]].copy()
    d["row"] = np.arange(len(df))
    d = d.sort_values(["scenario_id", "flow_id", "window_start"], kind="stable")
    fid = d.groupby(["scenario_id", "flow_id"], observed=True, sort=False).ngroup().to_numpy()
    first = d.groupby(fid)["window_start"].transform("min").to_numpy()
    pos = (d["window_start"].to_numpy() - first).astype(np.int64)
    n = fid.max() + 1
    L = L or int(pos.max()) + 1
    assert pos.max() < L, (pos.max(), L)
    Xr = transform(df, features)
    X = np.zeros((n, L, len(features)), dtype=np.float32)
    mask = np.zeros((n, L), dtype=bool)
    rec = -np.ones((n, L), dtype=np.int64)
    rows = d["row"].to_numpy()
    X[fid, pos] = Xr[rows]
    mask[fid, pos] = True
    rec[fid, pos] = rows
    yr = df["y"].to_numpy()
    y = np.zeros((n, L), dtype=np.int64)
    y[fid, pos] = yr[rows]
    first_rows = rows[np.r_[0, np.flatnonzero(np.diff(fid)) + 1]]
    return {"X": X, "mask": mask, "y": y, "rec": rec, "flow_y": yr[first_rows],
            "config_group": df["config_group"].to_numpy()[first_rows], "L": L, "features": list(features)}


def scaler(seq, idx):
    m = seq["mask"][idx]
    v = seq["X"][idx][m]
    mu, sd = v.mean(axis=0), v.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def flow_split(seq, rec_train_rows):
    """Flows whose records are in the training rows (config split keeps whole flows on one side)."""
    first_rec = seq["rec"][:, 0]
    tr = np.isin(first_rec, rec_train_rows)
    return np.flatnonzero(tr), np.flatnonzero(~tr)


def val_split(seq, train_idx, frac=0.1, seed=0):
    g = seq["config_group"][train_idx]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(train_idx, groups=g))
    return train_idx[a], train_idx[b]
