#!/usr/bin/env python3
"""EXP08 pilot: run sim/p1b_v2.cc at the lightest and heaviest grid points and score the acceptance checks
(experiments/EXP08_v2_dataset.md §2.2) before the grid runs.

    python3 analysis/v2_pilot.py --out results/<run> [--jobs 8] [--only REGEX]

Checks (pooled over the pilot scenarios):
  G1   forward TCP: application goodput <= receive throughput; ACK flows deliver no application bytes
  G7   attack start differs between seeds
  G8   flow-position rules: best threshold rule on a flow's first window and on its number of windows (F1)
  R3   benign UDP has many distinct tx_bytes_window values; the released audit's lookup rule (benign UDP values of
       the seed-1 scenarios, applied to the seed-2 scenarios: "value not seen => attack") scored on UDP records
  C01  SYN flood: the backlog fills; legitimate SYNs are refused during the attack
  cost wall time and peak memory per scenario
"""
import argparse, hashlib, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO

NS3 = os.path.realpath(os.path.join(REPO, "siblings/ns-3.47"))
BIN = os.path.join(NS3, "build/scratch/ns3.47-p1b_v2-default")
SRC = os.path.join(REPO, "sim/p1b_v2.cc")
LEVELS = {"light": dict(nTcp=5, nAttackers=100, attackType="bursty", nVoip=3, nVideo=3),
          "heavy": dict(nTcp=20, nAttackers=1000, attackType="constant", nVoip=10, nVideo=10)}
KIND = {("udp", "light"): dict(attackRate="500Kbps", packetSize=1024), ("udp", "heavy"): dict(attackRate="2Mbps", packetSize=64),
        ("syn", "light"): dict(synPps=50), ("syn", "heavy"): dict(synPps=200)}


def scenarios():
    for (kind, level), extra in KIND.items():
        for seed in (1, 2):
            p = dict(attackKind=kind, **LEVELS[level], **extra, seed=seed)
            yield f"v2pilot_{kind}_{level}_seed{seed}", p


def run_one(sid, p, out):
    work = os.path.join(out, "sim"); os.makedirs(os.path.join(work, "results"), exist_ok=True)
    tfile = os.path.join(work, f"{sid}.time")
    args = [f"--{k}={v}" for k, v in p.items()] + [f"--scenarioId={sid}"]
    r = subprocess.run(["/usr/bin/time", "-f", "%e %M", "-o", tfile, BIN, *args], cwd=work, capture_output=True, text=True)
    assert r.returncode == 0, (sid, r.stderr[-2000:])
    wall, kb = open(tfile).read().split()[-2:]
    for suffix in ("hybrid_windows", "summary"):
        os.replace(os.path.join(work, "results", f"{sid}_{suffix}.csv"), os.path.join(work, f"{sid}_{suffix}.csv"))
    return {"scenario_id": sid, **p, "wall_s": float(wall), "peak_rss_mb": int(kb) / 1024}


def f1(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def best_threshold(x, y):
    """Best F1 of the rules x >= t and x < t over all thresholds t."""
    best = (0.0, None)
    for t in np.unique(x):
        for name, p in ((f">={t}", x >= t), (f"<{t}", x < t)):
            best = max(best, (f1(y, p), name), key=lambda b: b[0])
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)            # the simulator runs in its own work folder
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "generator.txt"), "w") as f:
        f.write(f"source {SRC}\nsha256 {hashlib.sha256(open(SRC, 'rb').read()).hexdigest()}\nbinary {BIN}\n"
                f"binary_mtime {time.ctime(os.path.getmtime(BIN))}\nns3 {NS3} (not a git tree)\n")
    todo = [(s, p) for s, p in scenarios() if re.search(a.only, s)]
    with ThreadPoolExecutor(a.jobs) as ex:
        runs = pd.DataFrame(list(ex.map(lambda t: run_one(*t, a.out), todo)))
    summ = pd.concat([pd.read_csv(os.path.join(a.out, "sim", f"{s}_summary.csv")) for s, _ in todo])
    runs = runs.merge(summ[["scenario_id", "attack_start", "attack_stop", "n_transfers", "syn_accepted_legit",
                            "syn_refused_legit", "syn_accepted_attack", "syn_refused_attack", "max_half_open"]],
                      on="scenario_id")
    runs.to_csv(os.path.join(a.out, "pilot_runs.csv"), index=False)
    print(runs.to_string(index=False))
    d = pd.concat([pd.read_csv(os.path.join(a.out, "sim", f"{s}_hybrid_windows.csv")) for s, _ in todo])
    checks = []
    add = lambda name, value, ok, note="": checks.append({"check": name, "value": value, "pass": bool(ok), "note": note})
    fwd = d[(d.src_role == "tcp_client") & (d.rx_bytes_window > 0)]
    share = (fwd.goodput_app_mbps <= fwd.throughput_mbps + 1e-9).mean()
    add("G1 forward TCP goodput <= throughput (share of active records)", share, share > 0.95,
        "goodput can exceed throughput in a window when buffered out-of-order data is released")
    ack = d[(d.src_role == "server") & (d.protocol == "TCP")]
    add("G1 ACK flows: application bytes", int(ack.app_rx_bytes_window.sum()), ack.app_rx_bytes_window.sum() == 0)
    starts = runs.groupby([runs.attackKind, runs.nAttackers]).attack_start.nunique()
    add("G7 distinct attack starts per (kind, level) over 2 seeds", int(starts.min()), starts.min() == 2)
    fl = d.groupby(["scenario_id", "flow_id"]).agg(y=("attack_flag", "first"), first=("window_start", "min"),
                                                   n=("window_start", "size"))
    for col in ("first", "n"):
        b, rule = best_threshold(fl[col].to_numpy(), fl.y.to_numpy())
        add(f"G8 best flow rule on {col} (F1, per flow)", b, b < 0.95, rule)
    udp = d[d.protocol == "UDP"]
    ben = udp[udp.attack_flag == 0]
    add("R3 distinct tx_bytes_window, benign UDP", int(ben.tx_bytes_window.nunique()), ben.tx_bytes_window.nunique() > 20)
    seen = set(ben[ben.seed == 1].tx_bytes_window)
    t2 = udp[udp.seed == 2]
    b = f1(t2.attack_flag == 1, ~t2.tx_bytes_window.isin(seen))
    add("R3 lookup rule 'tx not a seed-1 benign UDP value => attack' (F1, UDP records, seed 2)", b, b < 0.95)
    syn = runs[runs.attackKind == "syn"]
    if len(syn):
        add("C01 SYN: backlog full in every SYN scenario", int((syn.max_half_open >= 128).sum()),
            (syn.max_half_open >= 128).all(), f"of {len(syn)}")
        add("C01 SYN: legitimate SYNs refused (sum)", int(syn.syn_refused_legit.sum()), syn.syn_refused_legit.sum() > 0)
    add("cost: max wall time per scenario (s)", runs.wall_s.max(), True, runs.loc[runs.wall_s.idxmax(), "scenario_id"])
    add("cost: max peak memory per scenario (MB)", runs.peak_rss_mb.max(), True)
    c = pd.DataFrame(checks)
    c.to_csv(os.path.join(a.out, "pilot_checks.csv"), index=False)
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
