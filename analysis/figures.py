#!/usr/bin/env python3
"""Data behind the manuscript figures "feature_correlation.png" and "network_performance_modern (1).png"
(computations ported from analysis/colab_untitled12.py; plotting there is cosmetic and not repeated here).

    python3 analysis/figures.py --out results/<run>

correlation.csv : |Pearson r| of each numeric behaviour feature with attack_flag, all records.
netperf.csv     : mean G_TCP, rho, delay (ms), jitter (ms) per group, two views:
  view=as_published  "Normal" = all benign records; "N=<n>" = attack-labelled records (= the attacker UDP flows,
                     whose G_TCP is 0 by definition) -- exactly what the figure plots;
  view=legit_tcp     legitimate TCP flows only: pre-attack windows vs attack-phase windows per N_udp, split by n_tcp.
                     Note: phase == "attack" includes window 3, which is mostly pre-attack (onset at 3.633 s), and
                     pre_attack includes window 0 (TCP slow start), so this view understates the degradation;
  view=legit_tcp_window  legitimate TCP flows, steady state before the attack (windows 1-2) vs the first fully attacked
                     windows (4-5, attack active in every scenario), per N_udp -- the like-for-like comparison.
netperf_tcp_by_window.csv : mean legitimate-TCP goodput per window (0-8) by N_udp and by attack duration.
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BEHAVIOUR, load

M = ["tcp_goodput_mbps", "packet_loss_rate", "delay_seconds", "jitter_seconds"]


def summary(view, group, d):
    return {"view": view, "group": group, "n": len(d), "G_TCP_mbps": d.tcp_goodput_mbps.mean(),
            "rho": d.packet_loss_rate.mean(), "delay_ms": 1000 * d.delay_seconds.mean(),
            "jitter_ms": 1000 * d.jitter_seconds.mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load("original", BEHAVIOUR + ["attack_flag", "n_attackers", "n_tcp", "protocol", "phase", "window_start",
                                        "attack_duration"])
    corr = pd.DataFrame({"feature": BEHAVIOUR, "abs_r": [abs(df[c].corr(df["attack_flag"])) for c in BEHAVIOUR]})
    corr.sort_values("abs_r", ascending=False).to_csv(os.path.join(a.out, "correlation.csv"), index=False)
    print(corr.sort_values("abs_r", ascending=False).to_string(index=False))
    rows = [summary("as_published", "Normal", df[df.attack_flag == 0])]
    rows += [summary("as_published", f"N={n}", df[(df.attack_flag == 1) & (df.n_attackers == n)])
             for n in sorted(df.n_attackers.unique())]
    tcp = df[df.protocol == "TCP"]
    for nt in sorted(tcp.n_tcp.unique()):
        t = tcp[tcp.n_tcp == nt]
        rows.append(summary("legit_tcp", f"n_tcp={nt} pre-attack", t[t.phase == "pre_attack"]))
        rows += [summary("legit_tcp", f"n_tcp={nt} attack N={n}", t[(t.phase == "attack") & (t.n_attackers == n)])
                 for n in sorted(t.n_attackers.unique())]
    for n in sorted(tcp.n_attackers.unique()):
        t = tcp[tcp.n_attackers == n]
        rows.append(summary("legit_tcp_window", f"N={n} windows 1-2", t[t.window_start.isin([1, 2])]))
        rows.append(summary("legit_tcp_window", f"N={n} windows 4-5", t[t.window_start.isin([4, 5])]))
    rows.append(summary("legit_tcp_window", "all windows 1-2", tcp[tcp.window_start.isin([1, 2])]))
    rows.append(summary("legit_tcp_window", "all windows 4-5", tcp[tcp.window_start.isin([4, 5])]))
    byw = pd.concat([tcp.groupby(["n_attackers", "window_start"])["tcp_goodput_mbps"].mean().unstack()
                     .rename(index=lambda n: f"N={n}"),
                     tcp.groupby(["attack_duration", "window_start"], observed=True)["tcp_goodput_mbps"].mean()
                     .unstack().rename(index=lambda d: f"duration={d}")])
    byw.to_csv(os.path.join(a.out, "netperf_tcp_by_window.csv"))
    print(byw.round(3).to_string())
    net = pd.DataFrame(rows)
    net.to_csv(os.path.join(a.out, "netperf.csv"), index=False)
    print(net.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
