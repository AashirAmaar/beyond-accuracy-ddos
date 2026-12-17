#!/usr/bin/env python3
"""Forward benign-TCP throughput, windows 1-2 vs 4-5, for N_tcp = 5 only (author 2026-12-14; writing tracker P19).

Reads EXP04's committed tcp_by_window.csv (results/2026-11-19_EXP04_legit_tcp); no simulation, no model. Same statistic
as EXP04 Part 1 (legit_tcp.py: mean of the per-window mean throughputs of windows 1-2 and of windows 4-5, per attacker
count), restricted to N_tcp = 5, the subset the benign-TCP figure plots (N_tcp = 5 has every attacker level, A8).
EXP04's logged Part 1 averages both client counts, so it differs for 100-1,000 attackers.

    python3 analysis/tcp_ntcp5_ranges.py --out results/<run>   -> tcp_ntcp5_windows.csv, ranges.csv
"""
import argparse, os
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                   "2026-11-19_EXP04_legit_tcp", "tcp_by_window.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = pd.read_csv(SRC)
    v = g[(g.cls == "benign_tcp_fwd") & (g.n_tcp == 5) & g.window_start.isin([1, 2, 4, 5])].copy()
    v["phase"] = v.window_start.map({1: "w1-2", 2: "w1-2", 4: "w4-5", 5: "w4-5"})
    t = v.groupby(["n_attackers", "phase"]).throughput_mean.mean().unstack().reset_index()
    t.to_csv(os.path.join(a.out, "tcp_ntcp5_windows.csv"), index=False)
    r = pd.DataFrame([dict(phase=p, min_mbps=t[p].min(), max_mbps=t[p].max(),
                           monotone_decreasing_in_attackers=bool(t[p].is_monotonic_decreasing)) for p in ("w1-2", "w4-5")])
    r.to_csv(os.path.join(a.out, "ranges.csv"), index=False)
    print(t.round(4).to_string(index=False)); print(r.to_string(index=False))


if __name__ == "__main__":
    main()
