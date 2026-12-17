#!/usr/bin/env python3
"""EXP04: legitimate TCP during the UDP flood, by direction (experiments/EXP04_legit_tcp_under_attack.md).

    python3 analysis/legit_tcp.py --flows <EXP01 flows.parquet> --instrumented <EXP01b g1g3_summary.csv> --out results/<run>

Part 1 (all records of `original`, no models)  -> tcp_by_window.csv
    per class (benign TCP forward / reverse = server->client ACK flows, attacker UDP for contrast) x n_tcp x n_attackers
    x window: throughput (mean, quartiles), lost_packets_window (per-window count), and the released
    packet_loss_rate, delay_seconds, jitter_seconds, which are cumulative since flow start (G3, EXP01).
Part 2 (instrumented run of EXP01 part B)       -> tcp_instrumented.csv
    the same classes with per-window loss, delay, jitter and application goodput, three scenarios.
Part 3 (refits, as grid.py)                     -> fpr_by_direction.csv, fpr_by_direction_summary.csv
    `original` 20% sample, configuration split, common.SEEDS, S3 and S4, the five models; false alarms on benign
    TCP split by direction, window and n_attackers; A_h = FPR x 3600 per direction.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, SEEDS, deterministic, features, load, load_sample, make_model, split

KEYS = ["scenario_id", "flow_id"]


def part1(flows, out):
    o = load("original", KEYS + ["n_tcp", "n_attackers", "window_start", "throughput_mbps", "lost_packets_window",
                                 "packet_loss_rate", "delay_seconds", "jitter_seconds"])
    o["scenario_id"] = o["scenario_id"].astype(str)
    o = o.merge(flows[KEYS + ["cls"]], on=KEYS, how="left", validate="many_to_one")
    o = o[o.cls != "benign_udp"]
    q = lambda p: (lambda x: x.quantile(p))
    g = o.groupby(["cls", "n_tcp", "n_attackers", "window_start"], observed=True).agg(
        n=("flow_id", "size"), throughput_mean=("throughput_mbps", "mean"), throughput_q25=("throughput_mbps", q(.25)),
        throughput_q50=("throughput_mbps", q(.5)), throughput_q75=("throughput_mbps", q(.75)),
        lost_packets_mean=("lost_packets_window", "mean"), loss_cum_mean=("packet_loss_rate", "mean"),
        delay_cum_ms=("delay_seconds", lambda x: 1000 * x.mean()),
        jitter_cum_ms=("jitter_seconds", lambda x: 1000 * x.mean())).reset_index()
    g.to_csv(os.path.join(out, "tcp_by_window.csv"), index=False)
    v = g[(g.cls == "benign_tcp_fwd") & g.window_start.isin([1, 2, 4, 5])].copy()
    v["phase"] = np.where(v.window_start < 3, "w1-2", "w4-5")
    print("forward TCP mean throughput (Mbps), windows 1-2 vs 4-5:\n" +
          v.groupby(["n_attackers", "phase"]).throughput_mean.mean().unstack().round(3).to_string())


def part2(instrumented, out):
    s = pd.read_csv(instrumented)
    s = s[s.cls != "benign_udp"]
    s.to_csv(os.path.join(out, "tcp_instrumented.csv"), index=False)
    print(s[s.cls == "benign_tcp_fwd"][["scenario_id", "window_start", "goodput_app_mbps", "throughput_mbps",
                                        "loss_cum_released", "loss_win_pooled", "delay_cum_ms", "delay_win_ms"]]
          .round(4).to_string(index=False))


def part3(flows, out):
    df = load_sample("original")
    df = df.merge(flows[KEYS + ["cls"]], on=KEYS, how="left", validate="many_to_one")
    assert df.cls.notna().all()
    rows, summ = [], []
    for seed in SEEDS:
        tr, te = split(df, "config", seed)
        test = df.iloc[te]
        ben = (test.y == 0).to_numpy() & (test.protocol == "TCP").to_numpy()
        for setting in ["S3", "S4"]:
            X = features(df, setting)
            for model in MODELS:
                m = deterministic(make_model(model).fit(X.iloc[tr], df["y"].iloc[tr]))
                pred = np.asarray(m.predict(X.iloc[te])).astype(int)
                t = pd.DataFrame({"direction": test.cls.to_numpy()[ben], "window": test.window_start.to_numpy()[ben],
                                  "n_attackers": test.n_attackers.to_numpy()[ben], "fp": pred[ben]})
                g = t.groupby(["direction", "window", "n_attackers"]).fp.agg(["size", "sum"]).reset_index() \
                    .rename(columns={"size": "n_benign", "sum": "fp"})
                g.insert(0, "model", model); g.insert(1, "setting", setting); g.insert(2, "seed", seed)
                rows.append(g)
                for d, x in t.groupby("direction"):
                    summ.append({"model": model, "setting": setting, "seed": seed, "direction": d,
                                 "n_benign": len(x), "fp": int(x.fp.sum()), "fpr": x.fp.mean()})
                print(seed, setting, model, {d: round(x.fp.mean(), 4) for d, x in t.groupby("direction")}, flush=True)
    pd.concat(rows).assign(fpr=lambda x: x.fp / x.n_benign).to_csv(os.path.join(out, "fpr_by_direction.csv"), index=False)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(out, "fpr_by_direction_seeds.csv"), index=False)
    agg = s.groupby(["model", "setting", "direction"]).agg(fpr_mean=("fpr", "mean"), fpr_sd=("fpr", "std"),
                                                         fp_total=("fp", "sum"), n_benign_total=("n_benign", "sum"))
    agg["A_h_mean"] = agg.fpr_mean * 3600; agg["A_h_sd"] = agg.fpr_sd * 3600
    share = s.groupby(["model", "setting", "direction"]).fp.sum() / s.groupby(["model", "setting"]).fp.sum()
    agg["share_of_tcp_false_alarms"] = share
    agg.reset_index().to_csv(os.path.join(out, "fpr_by_direction_summary.csv"), index=False)
    print(agg.round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", required=True); ap.add_argument("--instrumented", default="")
    ap.add_argument("--parts", default="1,2,3"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    flows = pd.read_parquet(a.flows, columns=KEYS + ["cls"])
    parts = a.parts.split(",")
    if "1" in parts:
        part1(flows, a.out)
    if "2" in parts:
        part2(a.instrumented, a.out)
    if "3" in parts:
        part3(flows, a.out)


if __name__ == "__main__":
    main()
