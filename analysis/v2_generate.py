#!/usr/bin/env python3
"""EXP08: generate the v2 grid with sim/p1b_v2.cc (experiments/EXP08_v2_dataset.md §2.3).

    python3 analysis/v2_generate.py --out results/<run> [--jobs 10] [--list]

Symmetric grid, 432 scenarios:
  udp: n_tcp {5, 20} x attackers {100, 300, 1000} x rate {500Kbps, 1Mbps, 2Mbps} x type {constant, bursty}
       x packet size {64, 1024} x benign UDP level {low: 3 VoIP + 3 video, high: 10 + 10} x seed {1, 2}  = 288
  syn: n_tcp x attackers x SYN rate {50, 100, 200 /s} x type x level x seed                              = 144
Scenarios run heaviest first (expected packet load), several at a time; finished scenarios are skipped, so an
interrupted run resumes in the same folder at the same commit. Output: sim/<scenario>_{hybrid_windows,summary}.csv,
runs.csv (wall time, peak memory, finish time per scenario).
"""
import argparse, itertools, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_pilot

LEVEL = {"low": (3, 3), "high": (10, 10)}
RATE_BPS = {"500Kbps": 0.5e6, "1Mbps": 1e6, "2Mbps": 2e6}


def grid():
    for kind in ("udp", "syn"):
        rates = list(RATE_BPS) if kind == "udp" else [50, 100, 200]
        pkts = [64, 1024] if kind == "udp" else [40]
        for n_tcp, n_att, rate, typ, pkt, lvl, seed in itertools.product(
                [5, 20], [100, 300, 1000], rates, ["constant", "bursty"], pkts, ["low", "high"], [1, 2]):
            p = dict(attackKind=kind, nTcp=n_tcp, nAttackers=n_att, attackType=typ, nVoip=LEVEL[lvl][0],
                     nVideo=LEVEL[lvl][1], seed=seed)
            if kind == "udp":
                p |= dict(attackRate=rate, packetSize=pkt)
                load = n_att * RATE_BPS[rate] / (8 * pkt)
                tag = f"{rate}_pkt{pkt}"
            else:
                p |= dict(synPps=rate)
                load = n_att * rate
                tag = f"{rate}pps"
            load *= 1.0 if typ == "constant" else 0.4
            yield f"v2_{kind}_tcp{n_tcp}_att{n_att}_{tag}_{typ}_bg{lvl}_seed{seed}", p, load


LOG_COLUMNS = ["scenario_id", "attackKind", "nTcp", "nAttackers", "attackType", "nVoip", "nVideo", "seed", "attackRate",
               "packetSize", "wall_s", "peak_rss_mb", "finished"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    todo = sorted(grid(), key=lambda t: -t[2])
    assert len(todo) == 432 and len({s for s, _, _ in todo}) == 432
    if a.list:
        for s, p, load in todo:
            print(s, p, round(load))
        return
    os.makedirs(os.path.join(a.out, "sim"), exist_ok=True)
    with open(os.path.join(a.out, "generator.txt"), "w") as f:
        import hashlib
        f.write(f"source {v2_pilot.SRC}\nsha256 {hashlib.sha256(open(v2_pilot.SRC, 'rb').read()).hexdigest()}\n"
                f"binary {v2_pilot.BIN}\nbinary_mtime {time.ctime(os.path.getmtime(v2_pilot.BIN))}\n")
    done = lambda s: os.path.exists(os.path.join(a.out, "sim", f"{s}_summary.csv"))
    todo = [(s, p) for s, p, _ in todo if not done(s)]
    print(f"{len(todo)} scenarios to run, {a.jobs} at a time", flush=True)
    log = os.path.join(a.out, "runs.csv")
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(v2_pilot.run_one, s, p, a.out): s for s, p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result() | {"finished": time.strftime("%F %T")}
            # fixed column order: SYN scenarios have no packetSize (empty field), so rows never shift
            pd.DataFrame([r]).reindex(columns=LOG_COLUMNS).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
            print(f"[{i}/{len(todo)}] {r['scenario_id']} {r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
