#!/usr/bin/env python3
"""EXP06: standard vs performance-aware features (experiments/EXP06_feature_ablation.md).

    python3 analysis/ablation.py --flows <EXP01 flows.parquet> --out results/<run> [--versions original,balanced]
    python3 analysis/ablation.py --versions v2 --out results/<run> [--threads 8]      (EXP09a: v2, no --flows needed)

Feature sets (new definitions; common.py's S1-S4 are unchanged):
  STD         tx_bytes_window, rx_bytes_window, throughput_mbps, lost_packets_window
  PERF        tcp_goodput_mbps, packet_loss_rate, delay_seconds, jitter_seconds
  PERF-G      packet_loss_rate, delay_seconds, jitter_seconds          (G_TCP is a protocol indicator, R1)
  STD+PERF    = S3
  STD+PERF-G  = S4
Splits: config (common.split, common.SEEDS) and heldout_nudp (train N_udp <= 300, test N_udp >= 1000; one split, the
model seed is fixed, so one fit per set and model). Models: common.MODELS. 20% scenario sample per version.
v2 (EXP09a plan §2, EXP06 plan table): all 432 scenarios (framework_v2.load_v2; benign classes from src_role) and the
per-window performance features: PERF = goodput_app, loss_win, delay_win, jitter_win; PERF-G drops goodput_app.
ablation.csv          one row per fit: metrics of common.metrics + FPR per benign class (TCP forward, TCP ACK, UDP)
ablation_summary.csv  mean and SD over seeds (config split) per version, split, set, model
--labels active (v2 only; author 2026-11-20): activity-aware labels as EXP09a (framework_v2.activity_aware).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, SEEDS, deterministic, load_sample, make_model, metrics, split

STD = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window"]
PERF = ["tcp_goodput_mbps", "packet_loss_rate", "delay_seconds", "jitter_seconds"]
SETS = {"STD": STD, "PERF": PERF, "PERF-G": PERF[1:], "STD+PERF": STD + PERF, "STD+PERF-G": STD + PERF[1:]}
PERF_W = ["goodput_app_mbps", "loss_win", "delay_win_s", "jitter_win_s"]    # v2 per-window definitions
SETS_V2 = {"STD": STD, "PERF": PERF_W, "PERF-G": PERF_W[1:], "STD+PERF": STD + PERF_W, "STD+PERF-G": STD + PERF_W[1:]}
KEYS = ["scenario_id", "flow_id"]


def splits(df):
    for seed in SEEDS:
        yield "config", seed, *split(df, "config", seed)
    idx = np.arange(len(df))
    yield "heldout_nudp", -1, idx[(df.n_attackers <= 300).to_numpy()], idx[(df.n_attackers >= 1000).to_numpy()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=0, help="threads per fit (0 = library default)")
    ap.add_argument("--versions", default="original,balanced"); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--labels", default="original", choices=["original", "active"], help="v2 only")
    a = ap.parse_args()
    assert a.labels == "original" or a.versions == "v2", "--labels active is defined for v2 only"
    os.makedirs(a.out, exist_ok=True)
    flows = pd.read_parquet(a.flows, columns=KEYS + ["cls"]) if a.flows else None
    path = os.path.join(a.out, "ablation.csv")
    for version in a.versions.split(","):
        if version == "v2":
            import framework_v2
            df, sets = framework_v2.load_v2(a.labels), SETS_V2
        else:
            assert flows is not None, "--flows is needed for the released versions"
            df, sets = load_sample(version), SETS
            df = df.merge(flows, on=KEYS, how="left", validate="many_to_one")
        assert df.cls.notna().all()
        print(f"{version}: {len(df):,} records", flush=True)
        for sp, seed, tr, te in splits(df):
            test = df.iloc[te]
            cls = test.cls.to_numpy()
            for name, cols in sets.items():
                X = df[cols]
                for model in a.models.split(","):
                    mm = make_model(model)
                    if a.threads:
                        import framework_v2
                        mm = framework_v2.with_threads(mm, a.threads)
                    m = deterministic(mm.fit(X.iloc[tr], df["y"].iloc[tr]))
                    pred = np.asarray(m.predict(X.iloc[te])).astype(int)
                    row = {"version": version, "labels": a.labels, "split": sp, "seed": seed, "set": name, "model": model,
                           "n_train": len(tr)} | metrics(test, pred)
                    for c in ("benign_tcp_fwd", "benign_tcp_rev", "benign_udp"):
                        row[f"fpr_{c}"] = float(pred[cls == c].mean()) if (cls == c).any() else np.nan
                    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                    print(f"{version} {sp} {seed} {name} {model} F1 {row['f1']:.4f} FPR fwd {row['fpr_benign_tcp_fwd']:.4f}",
                          flush=True)
    r = pd.read_csv(path)
    cols = ["f1", "ba", "precision", "recall", "fpr", "fpr_benign_tcp_fwd", "fpr_benign_tcp_rev", "fpr_benign_udp",
            "alarms_per_hour"]
    s = r.groupby(["version", "split", "set", "model"])[cols].agg(["mean", "std"])
    s.columns = [f"{c}_{st}" for c, st in s.columns]
    s.reset_index().to_csv(os.path.join(a.out, "ablation_summary.csv"), index=False)
    print(s[["f1_mean", "f1_std", "fpr_benign_tcp_fwd_mean"]].round(4).to_string())


if __name__ == "__main__":
    main()
