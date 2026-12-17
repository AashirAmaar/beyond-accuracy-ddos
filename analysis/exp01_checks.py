#!/usr/bin/env python3
"""EXP01: generator observations G2, G5, G7, G8 checked in the output (experiments/EXP01_generator_checks.md).

    python3 analysis/exp01_checks.py --flows results/<run>/flows.parquet --out results/<run>

g2_sources.csv        per scenario: benign UDP sources vs TCP client addresses; forward TCP flows vs n_tcp + min(n_tcp, 3)
g5_phase_by_window.csv window_start x phase record counts (`original`)
g7_attack_start.csv   distinct attack_start / attack_stop values per version
g8_flow_length.csv    flows by version, class, first window and number of windows
g8_rules.csv          rules that use only a flow's position in time, scored per record and per flow:
                      first_window>=3 (flow), n_windows<7 (flow), window_start>=3 (record; window_start is an S1 feature)
G1/G3 (instrumented run) are added by a later stage once sim/p1b_instrumented.cc has run.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load


def score(y, p):
    y = np.asarray(y).astype(bool); p = np.asarray(p).astype(bool)
    tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum()); tn = int((~p & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fpr": fp / (fp + tn) if fp + tn else np.nan}


def g2(flows, out):
    o = load("original", ["scenario_id", "n_tcp"]).drop_duplicates()
    o["scenario_id"] = o["scenario_id"].astype(str)
    rows = []
    for sid, f in flows.groupby("scenario_id"):
        tcp_src = set(f.loc[f.cls == "benign_tcp_fwd", "src_ip"])
        udp_src = set(f.loc[f.cls == "benign_udp", "src_ip"])
        rows.append({"scenario_id": sid, "n_benign_udp": len(udp_src),
                     "udp_on_tcp_client": udp_src <= tcp_src, "n_fwd_tcp": int((f.cls == "benign_tcp_fwd").sum()),
                     "n_rev_tcp": int((f.cls == "benign_tcp_rev").sum())})
    r = pd.DataFrame(rows).merge(o, on="scenario_id")
    r["expected_fwd_tcp"] = r.n_tcp + np.minimum(r.n_tcp, 3)
    r["fwd_tcp_as_expected"] = r.n_fwd_tcp == r.expected_fwd_tcp
    r.to_csv(os.path.join(out, "g2_sources.csv"), index=False)
    print(f"G2: benign UDP sent from TCP clients in {r.udp_on_tcp_client.sum()}/{len(r)} scenarios; "
          f"forward TCP flows = n_tcp + min(n_tcp,3) in {r.fwd_tcp_as_expected.sum()}/{len(r)}; "
          f"benign UDP flows per scenario {sorted(r.n_benign_udp.unique())}")


def g5(out):
    o = load("original", ["window_start", "phase"])
    t = pd.crosstab(o.window_start, o.phase.astype(str))
    t.to_csv(os.path.join(out, "g5_phase_by_window.csv"))
    print("G5: records by window_start x phase\n" + t.to_string())


def g7(out):
    rows = []
    for v in ("original", "balanced", "hard_udp"):
        o = load(v, ["attack_start", "attack_stop"])
        for c in ("attack_start", "attack_stop"):
            vc = o[c].value_counts()
            rows += [{"version": v, "column": c, "value": k, "records": int(n)} for k, n in vc.items()]
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(out, "g7_attack_start.csv"), index=False)
    print("G7:\n" + r.to_string(index=False))


def g8(out):
    length, rules = [], []
    for v in ("original", "balanced", "hard_udp"):
        o = load(v, ["scenario_id", "flow_id", "window_start", "attack_flag", "protocol"])
        k = ["scenario_id", "flow_id"]
        g = o.groupby(k, observed=True)["window_start"]
        o["first_window"] = g.transform("min"); o["n_windows"] = g.transform("size")
        fl = o.groupby(k, observed=True).agg(y=("attack_flag", "first"), protocol=("protocol", "first"),
                                             first_window=("first_window", "first"), n_windows=("n_windows", "first"))
        length.append(fl.groupby(["y", "protocol", "first_window", "n_windows"], observed=True).size()
                      .rename("flows").reset_index().assign(version=v))
        for rule, rec_pred, flow_pred in [
                ("first_window>=3", o.first_window >= 3, fl.first_window >= 3),
                ("n_windows<7", o.n_windows < 7, fl.n_windows < 7),
                ("window_start>=3 (record)", o.window_start >= 3, None)]:
            rules.append({"version": v, "rule": rule, "unit": "record", "population": "all",
                          **score(o.attack_flag, rec_pred)})
            udp = (o.protocol == "UDP").to_numpy()
            rules.append({"version": v, "rule": rule, "unit": "record", "population": "UDP",
                          **score(o.attack_flag[udp], rec_pred[udp])})
            if flow_pred is not None:
                rules.append({"version": v, "rule": rule, "unit": "flow", "population": "all",
                              **score(fl.y, flow_pred)})
    pd.concat(length).to_csv(os.path.join(out, "g8_flow_length.csv"), index=False)
    r = pd.DataFrame(rules)
    r.to_csv(os.path.join(out, "g8_rules.csv"), index=False)
    print("G8:\n" + r[["version", "rule", "unit", "population", "n", "f1", "recall", "fpr"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g2(pd.read_parquet(a.flows), a.out)
    g5(a.out); g7(a.out); g8(a.out)


if __name__ == "__main__":
    main()
