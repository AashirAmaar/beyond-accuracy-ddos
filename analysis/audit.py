#!/usr/bin/env python3
"""RQ-A shortcut audit on all 5,270,508 records (TABLE "Shortcut Audit"). No model, no sampling.

    python3 analysis/audit.py --out results/<run>
Writes audit.json and audit.csv (the distinct benign-UDP b_tx values with their counts).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import DATA, load, add_keys, split, SEEDS


def f1(y, p):
    tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols = ["attack_flag", "protocol", "tx_bytes_window", "phase", "attack_duration", "n_tcp", "n_attackers",
            "attack_rate", "attack_type", "packet_size"]
    df = add_keys(load("original", cols))
    r = {"records": len(df)}

    # generator fingerprint: distinct b_tx in benign UDP windows, and the lookup rule
    udp = df[df["protocol"] == "UDP"]
    benign_udp = udp[udp["y"] == 0]
    vals = benign_udp["tx_bytes_window"].value_counts()
    vals.rename_axis("tx_bytes_window").rename("benign_udp_windows").to_csv(os.path.join(a.out, "audit.csv"))
    r["benign_udp_distinct_tx"] = int(len(vals))
    r["benign_udp_tx_values"] = sorted(int(v) for v in vals.index)
    r["udp_records"] = len(udp)
    lookup = lambda known, frame: (~frame["tx_bytes_window"].isin(known)).astype(int).to_numpy()
    r["lookup_f1_all_udp"] = float(f1(udp["y"].to_numpy(), lookup(vals.index, udp)))
    # learned on training configurations only, tested on held-out configurations (each split seed)
    held = []
    for seed in SEEDS:
        tr, te = split(df, "config", seed)
        train, test = df.iloc[tr], df.iloc[te]
        known = train.loc[(train["protocol"] == "UDP") & (train["y"] == 0), "tx_bytes_window"].unique()
        tu = test[test["protocol"] == "UDP"]
        held.append(float(f1(tu["y"].to_numpy(), lookup(known, tu))))
    r["lookup_f1_heldout_configs_per_seed"] = held

    # label-activity consistency: attack-labelled windows in which the attacker sends nothing
    att = df[df["y"] == 1]
    silent = att[att["tx_bytes_window"] == 0]
    r["attack_records"] = len(att)
    r["attack_tx0_share"] = len(silent) / len(att)
    r["attack_tx0_postattack_short_share"] = float(
        ((silent["phase"] == "post_attack") & (silent["attack_duration"] == "short")).mean())

    # columns that reproduce the label exactly (one-to-one with it)
    # (one column at a time, so the full 29-column table never has to be in memory)
    import pyarrow.parquet as pq
    same = []
    for c in pq.read_schema(os.path.join(DATA, "cache", "original.parquet")).names:
        if c == "label":
            continue
        col = load("original", [c])[c]
        t = pd.DataFrame({"c": col.astype(str) if col.dtype.name == "category" else col, "y": df["y"]})
        if t.groupby("c")["y"].nunique().max() == 1 and t.groupby("y")["c"].nunique().max() == 1:
            same.append(c)
        del col, t
    r["columns_identical_to_label"] = same
    json.dump(r, open(os.path.join(a.out, "audit.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
