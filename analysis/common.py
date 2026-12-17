"""Shared definitions for the Paper B evaluation framework: data, feature settings, splits, models, metrics.

Everything a table depends on is defined once here, following the manuscript's Methods
(main_revised.tex, Sections III-IV):
  * feature settings S1-S4 (TABLE "Feature Settings"),
  * configuration group g = (n_tcp, n_attackers, attack_rate, attack_type, attack_duration, packet_size),
    432 groups over 864 scenarios (the run seed is excluded),
  * split protocols row / scenario / config (80/20, five seeds),
  * the 20% sample of whole scenarios used by all model-based experiments,
  * the five models with the hyperparameters of TABLE "Hyperparameter Configuration",
  * metrics incl. benign recall, FPR per benign protocol and false alarms per benign flow-hour A_h.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
SOURCES = {
    "original": "released/classification_all_attackers_ml_dataset.csv",   # 5,270,508 records, IR 23.4:1
    "balanced": "released/balanced_ddos_classification_dataset.csv",      # 432,216 records, 1:1
    "hard_udp": "hard_udp_extension/hard_udp_background_extension_dataset.csv",  # 456,786 records
    "v2": "v2/v2.parquet",    # EXP08 v2 dataset, built by analysis/build_v2.py (read directly, no CSV)
}
V2_CONFIG_KEYS = ["attack_kind", "n_voip", "n_video"]   # extra grid factors of v2; absent from the released versions

BEHAVIOUR = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window",
             "tcp_goodput_mbps", "packet_loss_rate", "delay_seconds", "jitter_seconds"]          # S3 (8)
S4 = [c for c in BEHAVIOUR if c != "tcp_goodput_mbps"]                                       # S4 (7)
# never features (as in the Colab notebook's always_remove): the label and its alias, identifiers and the run seed.
# What remains for S1 is the manuscript's 21 features (bandwidth and delay are constant; no model can use them).
EXCLUDED = ["label", "attack_flag", "scenario_id", "flow_id", "dataset_source", "duration_seconds",
            "attack_start", "seed"]
CONFIG_KEYS = ["n_tcp", "n_attackers", "attack_rate", "attack_type", "attack_duration", "packet_size"]
SETTINGS = ["S1", "S2", "S3", "S4"]
MODELS = ["RF", "XGBoost", "LightGBM", "CatBoost", "LogReg"]
SEEDS = [42, 123, 456, 789, 1024]   # the five split seeds of the Colab notebook (analysis/colab_untitled12.py)
SAMPLE_FRAC, SAMPLE_SEED = 0.20, 42


def load(name, columns=None, filters=None):
    """One dataset version as a DataFrame (cached as parquet in data/cache on first use). Text columns come
    back as pandas categoricals to keep the 5.27M-record version within a few GB of memory."""
    import pyarrow.parquet as pq
    cache = os.path.join(DATA, "cache", f"{name}.parquet")
    if SOURCES[name].endswith(".parquet"):
        cache = os.path.join(DATA, SOURCES[name])
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pd.read_csv(os.path.join(DATA, SOURCES[name])).to_parquet(cache)
    return pq.read_table(cache, columns=columns, filters=filters).to_pandas(strings_to_categorical=True)


def add_keys(df):
    """y (attack = 1) and the configuration group as an integer code. The codes follow the sorted order of the
    string key "n_tcp|n_attackers|attack_rate|attack_type|attack_duration|packet_size" used in the Colab
    notebook, so GroupShuffleSplit (which sorts the unique groups) draws exactly the same configurations."""
    df["y"] = df["attack_flag"].astype(np.int8)
    keys = CONFIG_KEYS + [k for k in V2_CONFIG_KEYS if k in df.columns]   # released versions: CONFIG_KEYS only
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(df[keys].astype(object)))
    keys = np.array(["|".join(map(str, u)) for u in uniques])
    rank = np.empty(len(keys), dtype=np.int32)
    rank[np.argsort(keys, kind="stable")] = np.arange(len(keys))
    df["config_group"] = rank[codes]
    return df


def load_sample(name, frac=SAMPLE_FRAC, seed=SAMPLE_SEED, columns=None):
    """The 20% sample of whole scenarios of one dataset version, drawn once before any split
    (group structure preserved). frac=1 loads the whole version."""
    if frac >= 1:
        return add_keys(load(name, columns))
    ids = np.sort(load(name, ["scenario_id"])["scenario_id"].astype(str).unique())
    keep = np.random.RandomState(seed).choice(ids, size=int(round(frac * len(ids))), replace=False)
    df = load(name, columns, filters=[("scenario_id", "in", list(keep))])
    return add_keys(df.sort_values(["scenario_id", "window_start", "flow_id"], kind="stable").reset_index(drop=True))


def features(df, setting):
    """Feature matrix for S1-S4; categorical columns label-encoded (S1/S2)."""
    if setting == "S3":
        return df[BEHAVIOUR]
    if setting == "S4":
        return df[S4]
    drop = EXCLUDED + ["y", "config_group"] + (["protocol", "phase"] if setting == "S2" else [])
    X = df.drop(columns=[c for c in drop if c in df.columns])
    for c in X.columns:
        if X[c].dtype == object or isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = pd.Series(pd.factorize(X[c].astype(str), sort=True)[0], index=X.index)
    return X


def split(df, protocol, seed, test_size=0.20):
    """Train/test row indices for protocol row | scenario | config."""
    idx = np.arange(len(df))
    if protocol == "row":
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=df["y"])
    key = {"scenario": "scenario_id", "config": "config_group"}[protocol]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(idx, groups=df[key]))


def make_model(name):
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric="logloss",
                             random_state=42, n_jobs=-1)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42,
                              verbose=-1)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_state=42, verbose=0, allow_writing_files=False,
                                  thread_count=-1)
    if name == "LogReg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    raise ValueError(name)


def deterministic(model):
    """Random forests score on one thread: with n_jobs=-1 the per-tree probabilities are summed in whatever order
    the threads finish, so scores differ in the last bits between runs and ties at 0.5 can flip. Call after fit."""
    from sklearn.ensemble import RandomForestClassifier
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=1)
    return model


def metrics(test, pred):
    """Classification metrics on a test frame (needs y, protocol) and 0/1 predictions."""
    y = test["y"].to_numpy()
    pred = np.asarray(pred).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    ben = tn / (tn + fp) if tn + fp else float("nan")
    out = {"n_test": len(y), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
           "accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec,
           "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "ba": (rec + ben) / 2, "benign_recall": ben, "fpr": 1 - ben, "alarms_per_hour": (1 - ben) * 3600}
    benign = y == 0
    for proto in ("TCP", "UDP"):
        m = benign & (test["protocol"].to_numpy() == proto)
        out[f"fpr_{proto.lower()}"] = float(pred[m].mean()) if m.any() else float("nan")
        out[f"n_benign_{proto.lower()}"] = int(m.sum())
    return out


def per_window(test, pred):
    """Per-scenario, per-window confusion counts (window_start 0..8) for RQ5 (per-window recall, time-to-detect)."""
    t = pd.DataFrame({"scenario_id": test["scenario_id"].to_numpy(), "w": test["window_start"].to_numpy(),
                      "y": test["y"].to_numpy(), "p": np.asarray(pred).astype(int)})
    g = t.groupby(["scenario_id", "w", "y"])["p"].agg(["sum", "count"]).reset_index()
    return g.rename(columns={"sum": "flagged", "count": "n"})
