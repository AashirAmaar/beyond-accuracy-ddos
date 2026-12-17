#!/usr/bin/env python3
"""EXP13b: balanced-accuracy summaries of the released data that the revised Methods name (writing session 2026-11-23).

    python3 analysis/released_ba.py --out results/<run>

No model is fitted. Outputs:
split_summary.csv
    From review_2026-11-09/grid/grid.csv: per version, setting, model and split protocol, the mean and SD (ddof 1) over
    the five split seeds of F1 and BA, the gap to the configuration-level split (protocol mean minus config mean), and
    the ratio of the protocol's across-seed SD to the config SD. Columns: version, setting, model, protocol, n_seeds,
    f1_mean, f1_sd, ba_mean, ba_sd, d_f1_vs_config, d_ba_vs_config, sd_ratio_f1, sd_ratio_ba.
lookup_rule.csv
    The audit's byte-count lookup rule ("b_tx not among the benign-UDP training values => attack"), learned on the
    training configurations and scored on the UDP records of the held-out configurations, per split seed, exactly as
    analysis/audit.py, plus BA, recall and benign recall; and the same rule learned and scored on all UDP records
    (seed = all). Versions original (all records) and hard_udp (all records). Columns: version, seed, n_udp_test, tp,
    fp, fn, tn, f1, ba, recall, benign_recall.
flow_position_rules.csv
    BA of the flow-position rules of 2026-11-16_EXP01_generator_checks/g8_rules.csv (confusion counts as stored there).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, add_keys, split, SEEDS

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
GRID = os.path.join(R, "review_2026-11-09", "grid", "grid.csv")
G8 = os.path.join(R, "2026-11-16_EXP01_generator_checks", "g8_rules.csv")
COLS = ["attack_flag", "protocol", "tx_bytes_window", "n_tcp", "n_attackers", "attack_rate", "attack_type",
        "attack_duration", "packet_size"]


def scores(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan; ben = tn / (tn + fp) if tn + fp else np.nan
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                ba=(rec + ben) / 2, recall=rec, benign_recall=ben)


def split_summary():
    g = pd.read_csv(GRID)
    s = g.groupby(["version", "setting", "model", "protocol"]).agg(
        n_seeds=("seed", "nunique"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        ba_mean=("ba", "mean"), ba_sd=("ba", "std")).reset_index()
    c = s[s.protocol == "config"].set_index(["version", "setting", "model"])
    k = s.set_index(["version", "setting", "model"])
    s["d_f1_vs_config"] = (k.f1_mean - c.f1_mean.reindex(k.index)).to_numpy()
    s["d_ba_vs_config"] = (k.ba_mean - c.ba_mean.reindex(k.index)).to_numpy()
    s["sd_ratio_f1"] = (k.f1_sd / c.f1_sd.reindex(k.index)).to_numpy()
    s["sd_ratio_ba"] = (k.ba_sd / c.ba_sd.reindex(k.index)).to_numpy()
    return s


def lookup_rule():
    rows = []
    lookup = lambda known, frame: (~frame["tx_bytes_window"].isin(known)).astype(int).to_numpy()
    for version in ["original", "hard_udp"]:
        df = add_keys(load(version, COLS))
        udp = df[df["protocol"] == "UDP"]
        known = udp.loc[udp["y"] == 0, "tx_bytes_window"].unique()
        rows.append(dict(version=version, seed="all", n_udp_test=len(udp), **scores(udp["y"].to_numpy(), lookup(known, udp))))
        for seed in SEEDS:
            tr, te = split(df, "config", seed)
            train, test = df.iloc[tr], df.iloc[te]
            known = train.loc[(train["protocol"] == "UDP") & (train["y"] == 0), "tx_bytes_window"].unique()
            tu = test[test["protocol"] == "UDP"]
            rows.append(dict(version=version, seed=seed, n_udp_test=len(tu), **scores(tu["y"].to_numpy(), lookup(known, tu))))
        del df, udp
    return pd.DataFrame(rows)


def flow_position():
    g = pd.read_csv(G8)
    g["benign_recall"] = g.tn / (g.tn + g.fp)
    g["ba"] = (g.recall + g.benign_recall) / 2
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = split_summary(); s.to_csv(os.path.join(a.out, "split_summary.csv"), index=False)
    f = flow_position(); f.to_csv(os.path.join(a.out, "flow_position_rules.csv"), index=False)
    l = lookup_rule(); l.to_csv(os.path.join(a.out, "lookup_rule.csv"), index=False)
    pd.set_option("display.width", 220)
    print(s[s.setting == "S4"].round(4).to_string(index=False))
    print(l.round(4).to_string(index=False))
    print(f[["version", "rule", "unit", "population", "f1", "ba"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
