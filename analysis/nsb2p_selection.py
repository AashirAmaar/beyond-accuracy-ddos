#!/usr/bin/env python3
"""EXP16/EXP17: the selection table of every tuned method (plan §2.10), written before any final fit reads a test
group (code freeze, D30). Reads <tune run>/<method>/selection.json, trials.csv and confirm.csv.

    python3 analysis/nsb2p_selection.py --tuned <tune run> [<tune run> ...] --out <dir>   -> selection.csv
"""
import argparse, glob, json, os
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--tuned", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rows = []
    for d in a.tuned:
        for f in sorted(glob.glob(os.path.join(d, "*", "selection.json"))):
            s = json.load(open(f)); t = pd.read_csv(os.path.join(os.path.dirname(f), "trials.csv"))
            rows.append({"method": s["method"], "tune_run": os.path.basename(d.rstrip("/")), "trials": len(t),
                         "best_trial": s["best_trial"], "adopted_trial": s["adopted_trial"], "config": json.dumps(s["config"], sort_keys=True),
                         "default_val_fpr_udp_mean": s["default_mean"], "default_sd": s["default_sd"],
                         "best_val_fpr_udp_mean": s["best_mean"], "best_sd": s["best_sd"],
                         "search_trial0_fpr_udp": float(t.fpr_udp.iloc[0]), "search_best_fpr_udp": float(t.fpr_udp.min())})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "selection.csv"), index=False)
    print(pd.DataFrame(rows).drop(columns=["config"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
