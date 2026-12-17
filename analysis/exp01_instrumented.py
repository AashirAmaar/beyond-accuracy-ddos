#!/usr/bin/env python3
"""EXP01 part B: G1 (goodput) and G3 (cumulative delay, jitter, loss) measured with sim/p1b_instrumented.cc.

    python3 analysis/exp01_instrumented.py --out results/<run>

Runs the instrumented generator (released generator + extra columns only) on three released scenarios, checks that
its released columns are byte-identical to the released per-scenario files, and compares:
  G1: tcp_goodput_mbps (released, = receive throughput) vs goodput_app_mbps (application bytes at the server sinks);
  G3: packet_loss_rate, delay_seconds, jitter_seconds (released, cumulative) vs loss_win, delay_win_s, jitter_win_s.
Outputs: sim/<scenario>_hybrid_windows.csv, sim_runs.csv (wall time, peak memory, byte identity),
g1g3_instrumented.csv (every record with class and direction), g1g3_summary.csv (means per class x window).
"""
import argparse, hashlib, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO

NS3 = os.path.realpath(os.path.join(REPO, "siblings/ns-3.47"))
BIN = os.path.join(NS3, "build/scratch/ns3.47-p1b_instrumented-default")
SRC = os.path.join(REPO, "sim/p1b_instrumented.cc")
RELEASED = os.environ.get("NSB_PER_SCENARIO", os.path.join(REPO, "data/per_scenario"))   # released per-scenario outputs (README.md "Data")
FIXED = ["--randomAttackStart=true", "--bottleneckRate=50Mbps", "--linkDelay=10ms"]
SCENARIOS = {   # scenario id -> (released folder, arguments)
    "perfmed_tcp5_att100_typeconstant_rate500Kbps_pkt1024_durshort_seed1": "performance_medium_overnight_benchmark",
    "perfmed_tcp20_att1000_typeconstant_rate2Mbps_pkt64_durlong_seed1": "performance_medium_overnight_benchmark",
    "perfhighbot_tcp5_att3000_typeconstant_rate2Mbps_pkt64_durlong_seed1": "performance_highbot_overnight_benchmark",
}
N_RELEASED_COLS = 33


def args_of(sid):
    m = re.match(r"perf\w+?_tcp(\d+)_att(\d+)_type(\w+?)_rate(\w+?)_pkt(\d+)_dur(\w+?)_seed(\d+)$", sid)
    n_tcp, n_att, typ, rate, pkt, dur, seed = m.groups()
    return [f"--nTcp={n_tcp}", f"--nAttackers={n_att}", f"--attackType={typ}", f"--attackRate={rate}",
            f"--packetSize={pkt}", f"--attackDuration={dur}", f"--seed={seed}", f"--scenarioId={sid}"] + FIXED


def run_one(sid, out):
    work = os.path.join(out, "sim"); os.makedirs(os.path.join(work, "results"), exist_ok=True)
    tfile = os.path.join(work, f"{sid}.time")
    t0 = time.time()
    p = subprocess.run(["/usr/bin/time", "-f", "%e %M", "-o", tfile, BIN, *args_of(sid)], cwd=work,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    wall, peak_kb = open(tfile).read().split()[-2:]
    produced = os.path.join(work, "results", f"{sid}_hybrid_windows.csv")
    final = os.path.join(work, f"{sid}_hybrid_windows.csv"); os.replace(produced, final)
    released = os.path.join(RELEASED, SCENARIOS[sid], f"{sid}_hybrid_windows.csv")
    with open(final) as f:
        prefix = "".join(",".join(line.rstrip("\n").split(",")[:N_RELEASED_COLS]) + "\n" for line in f)
    identical = prefix.encode() == open(released, "rb").read()
    return {"scenario_id": sid, "wall_s": float(wall), "peak_rss_mb": int(peak_kb) / 1024,
            "released_columns_identical": identical, "elapsed_s": time.time() - t0}


def classify(d):
    d["direction"] = np.where(d.dst_port.isin([5000, 6000, 7000]), "forward", "reverse")
    d["cls"] = np.select([d.attack_flag == 1, d.protocol == "UDP", d.direction == "forward"],
                         ["attack", "benign_udp", "benign_tcp_fwd"], "benign_tcp_rev")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "generator.txt"), "w") as f:
        f.write(f"source {SRC}\nsha256 {hashlib.sha256(open(SRC, 'rb').read()).hexdigest()}\nbinary {BIN}\n"
                f"binary_mtime {time.ctime(os.path.getmtime(BIN))}\nns3 {NS3} (not a git tree)\n")
    with ThreadPoolExecutor(len(SCENARIOS)) as ex:
        runs = pd.DataFrame(list(ex.map(lambda s: run_one(s, a.out), SCENARIOS)))
    runs.to_csv(os.path.join(a.out, "sim_runs.csv"), index=False)
    print(runs.to_string(index=False))
    assert runs.released_columns_identical.all(), "instrumented output differs from the released file"
    d = pd.concat([pd.read_csv(os.path.join(a.out, "sim", f"{s}_hybrid_windows.csv")) for s in SCENARIOS])
    d = classify(d)
    d.to_csv(os.path.join(a.out, "g1g3_instrumented.csv"), index=False)
    s = d.groupby(["scenario_id", "cls", "window_start"]).agg(
        n=("flow_id", "size"), throughput_mbps=("throughput_mbps", "mean"),
        tcp_goodput_mbps_released=("tcp_goodput_mbps", "mean"), goodput_app_mbps=("goodput_app_mbps", "mean"),
        loss_cum_released=("packet_loss_rate", "mean"), loss_win=("loss_win", "mean"),
        delay_cum_ms=("delay_seconds", lambda x: 1000 * x.mean()), delay_win_ms=("delay_win_s", lambda x: 1000 * x.mean()),
        jitter_cum_ms=("jitter_seconds", lambda x: 1000 * x.mean()), jitter_win_ms=("jitter_win_s", lambda x: 1000 * x.mean()),
        lost_packets=("lost_packets_window", "sum"), rx_packets=("rx_packets_window", "sum")).reset_index()
    s["loss_win_pooled"] = s.lost_packets / (s.lost_packets + s.rx_packets).replace(0, np.nan)
    s.to_csv(os.path.join(a.out, "g1g3_summary.csv"), index=False)
    print(s[s.cls == "benign_tcp_fwd"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
