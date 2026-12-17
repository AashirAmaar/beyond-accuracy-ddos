#!/usr/bin/env python3
"""EXP15: generate NSB-2P (NSB-2 traffic with packet captures and per-scenario attack windows) with sim/p1b_v2p.cc.

    python3 analysis/v2p_generate.py --list --out <dir>                        # scenario tables only (no simulation)
    python3 analysis/v2p_generate.py --split dev|sealed --out <dir> [--jobs 8]  # simulate (resumable)

Grids (METHOD_PLAN.md, decisions D2/D3 of 2026-11-23):
  main      = the NSB-2 grid: udp n_tcp {5,20} x attackers {100,300,1000} x rate {500Kbps,1Mbps,2Mbps} x type
              {constant,bursty} x packet {64,1024} x benign UDP {low 3+3, high 10+10}; syn n_tcp x attackers x
              {50,100,200} SYN/s x type x level                                                     (216 configurations)
  low-load  = weak UDP floods: mean offered attack load at the IP layer <= 50% of the 50 Mbps bottleneck. attackRate is
              the OnOff application (payload) rate, so the IP-layer load is n x rate x (packet + 28) / packet x duty
              (duty 1 constant, 0.4 bursty); per-node rates are U[0.5,1.5] x nominal and bursts run at full rate, so the
              bound holds for the mean, not for every instant. udp n_tcp x attackers {10,25,50} x rate {150Kbps,300Kbps}
              x type x packet x level (0.6-21.6 Mbps). Weak SYN floods (author 2026-11-23): total nominal SYN rate at
              most 50% of the server's backlog capacity (128 entries / 3 s timeout = 42.7 new half-open entries/s, so
              <= 21): attackers {10,25,50} x total {10, 20} SYN/s (per attacker = total / attackers) x type x level
                                                                                                    (144 configurations)
Queue factor (author 2026-11-23): every configuration runs with queue {fqcodel, fifo100}: fqcodel = the ns-3.47
default (FqCoDel root disc, device queue 100 packets); fifo100 = FifoQueueDisc of 100 packets and a device queue of
1 packet on every device (p1b_v2p.cc --queue; checked with analysis/queue_check.py --set nsb2p).
Per split: (216 + 144) configurations x 2 queues x 2 seeds = 1,440 scenarios.
Splits: dev = simulation seeds 1, 2; sealed = seeds 3, 4 (the final test; never read before the final run). Dev is
generated and checked fully before sealed is generated.
Scenario ids carry the split ("nsb2p_dev_..." / "nsb2p_sealed_..."); p1b_v2p.cc derives each scenario's random run from
its id, so every scenario has its own attack window.

Per scenario the simulator writes <id>_hybrid_windows.csv, <id>_summary.csv and header-only captures (snaplen 96)
<id>_gateway.pcap (router, before the bottleneck queue, packets to/from the server) and <id>_server.pcap (server side,
after the queue); each pcap is compressed with zstd (--zstd-level, default 19 as decision D7) at once and the raw file deleted. SHA256SUMS lists every output
file with its sha256 and is extended after each scenario; runs.csv logs wall time and peak memory (fixed columns
LOG_COLUMNS). A failed scenario is logged in failed.csv and the others continue; a resume reruns every scenario not in
runs.csv. Safety for unattended runs: each simulation runs under prlimit (address-space limit --mem-limit-gb) and choom
(OOM score 500), so a runaway simulation fails alone, and under a wall-time limit (--timeout-h); a scenario waits (up
to 30 min) while free disk is below --min-free-gb. (No preexec_fn: it is unsafe in a thread pool.)
"""
import argparse, hashlib, itertools, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS3 = os.path.realpath(os.path.join(REPO, "siblings/ns-3.47"))
BIN = os.path.join(NS3, "build/scratch/ns3.47-p1b_v2p-default")
SRC = os.path.join(REPO, "sim/p1b_v2p.cc")
LEVEL = {"low": (3, 3), "high": (10, 10)}
BPS = {"150Kbps": 0.15e6, "300Kbps": 0.3e6, "500Kbps": 0.5e6, "1Mbps": 1e6, "2Mbps": 2e6}
SEEDS = {"dev": [1, 2], "sealed": [3, 4]}
QUEUES = ["fqcodel", "fifo100"]
_lock = threading.Lock()
LOG_COLUMNS = ["scenario_id", "queue", "part", "attackKind", "wall_s", "peak_rss_mb", "zstd_s", "raw_pcap_bytes",
               "bytes_out", "finished"]
LIMITS = {"mem_gb": 4.0, "min_free_gb": 10.0, "timeout_h": 8.0, "zstd_level": 19}


def _wrap(cmd):
    """Address-space limit and raised OOM score for one simulation, applied by exec wrappers (thread-safe)."""
    return ["prlimit", f"--as={int(LIMITS['mem_gb'] * 2**30)}", "--", "choom", "-n", "500", "--", *cmd]


def _wait_for_disk(path):
    for _ in range(30):
        if shutil.disk_usage(path).free / 2**30 >= LIMITS["min_free_gb"]: return
        time.sleep(60)
    raise RuntimeError(f"free disk below {LIMITS['min_free_gb']} GB for 30 min")


def grid(split):
    rows = []
    for part, att, udp_rates, syn_rates in (("main", [100, 300, 1000], ["500Kbps", "1Mbps", "2Mbps"], [50, 100, 200]),
                                            ("lowload", [10, 25, 50], ["150Kbps", "300Kbps"], ["tot10", "tot20"])):
        for kind in ("udp", "syn"):
            rates = udp_rates if kind == "udp" else syn_rates
            pkts = [64, 1024] if kind == "udp" else [40]
            for queue, n_tcp, n_att, rate, typ, pkt, lvl, seed in itertools.product(
                    QUEUES, [5, 20], att, rates, ["constant", "bursty"], pkts, ["low", "high"], SEEDS[split]):
                p = dict(queue=queue, attackKind=kind, nTcp=n_tcp, nAttackers=n_att, attackType=typ,
                         nVoip=LEVEL[lvl][0], nVideo=LEVEL[lvl][1], seed=seed)
                if kind == "udp":
                    p |= dict(attackRate=rate, packetSize=pkt)
                    load = n_att * BPS[rate] / (8 * pkt); tag = f"{rate}_pkt{pkt}"   # payload rate / payload size
                    offered_mbps = n_att * BPS[rate] * (pkt + 28) / pkt * (1.0 if typ == "constant" else 0.4) / 1e6
                else:
                    if isinstance(rate, str):                       # low-load: total rate split over the attackers
                        total = int(rate[3:]); p |= dict(synPps=total / n_att); load = total; tag = f"tot{total}pps"
                    else:
                        p |= dict(synPps=rate); load = n_att * rate; tag = f"{rate}pps"
                    offered_mbps = float("nan")
                load *= 1.0 if typ == "constant" else 0.4
                sid = f"nsb2p_{split}_{queue}_{part}_{kind}_tcp{n_tcp}_att{n_att}_{tag}_{typ}_bg{lvl}_seed{seed}"
                rows.append(dict(scenario_id=sid, split=split, part=part, **p, offered_attack_mbps=offered_mbps,
                                 expected_attack_pps=load))
    return pd.DataFrame(rows)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def run_one(row, out):
    sid = row["scenario_id"]
    out = os.path.abspath(out)
    work = os.path.join(out, "sim"); os.makedirs(os.path.join(work, "results"), exist_ok=True)
    keys = ["queue", "attackKind", "nTcp", "nAttackers", "attackType", "nVoip", "nVideo", "seed", "attackRate", "packetSize", "synPps"]
    args = [f"--{k}={int(row[k]) if isinstance(row[k], float) and float(row[k]).is_integer() else row[k]}"
            for k in keys if k in row and pd.notna(row[k])]
    args += [f"--scenarioId={sid}", "--capture=both", "--snaplen=96"]
    tfile = os.path.join(work, f"{sid}.time")
    _wait_for_disk(out)
    r = subprocess.run(_wrap(["/usr/bin/time", "-f", "%e %M", "-o", tfile, BIN, *args]), cwd=work, capture_output=True,
                       text=True, timeout=LIMITS["timeout_h"] * 3600)
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {r.stderr[-2000:]}")
    outputs = []
    for suffix in ("hybrid_windows.csv", "summary.csv"):
        dst = os.path.join(work, f"{sid}_{suffix}"); os.replace(os.path.join(work, "results", f"{sid}_{suffix}"), dst)
        outputs.append(dst)
    zs, raw_bytes = 0.0, 0
    for view in ("gateway", "server"):
        raw = os.path.join(work, "results", f"{sid}_{view}.pcap"); dst = os.path.join(work, f"{sid}_{view}.pcap.zst")
        raw_bytes += os.path.getsize(raw); t0 = time.time()
        subprocess.run(["zstd", "-q", f"-{LIMITS['zstd_level']}", "-T1", "-f", raw, "-o", dst], check=True); os.remove(raw)
        zs += time.time() - t0
        outputs.append(dst)
    wall, kb = open(tfile).read().split()[-2:]
    with _lock:
        with open(os.path.join(out, "SHA256SUMS"), "a") as f:
            for o in outputs: f.write(f"{sha(o)}  sim/{os.path.basename(o)}\n")
    return {"scenario_id": sid, "queue": row["queue"], "part": row["part"], "attackKind": row["attackKind"],
            "wall_s": float(wall), "peak_rss_mb": int(kb) / 1024, "zstd_s": round(zs, 1), "raw_pcap_bytes": raw_bytes,
            "bytes_out": sum(os.path.getsize(o) for o in outputs), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}


def ns3_state():
    """The ns-3.47 tree is not a git repository: record the build configuration and the scratch links instead."""
    lines = [f"ns3_tree {NS3}"]
    for f in ("VERSION", "cmake-cache/CMakeCache.txt"):
        p = os.path.join(NS3, f)
        if os.path.exists(p): lines.append(f"{f} sha256 {sha(p)}")
    for f in sorted(os.listdir(os.path.join(NS3, "scratch"))):
        p = os.path.join(NS3, "scratch", f)
        if os.path.islink(p): lines.append(f"scratch/{f} -> {os.readlink(p)}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--split", choices=["dev", "sealed"])
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--list", action="store_true")
    ap.add_argument("--mem-limit-gb", type=float, default=4.0); ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--timeout-h", type=float, default=8.0)
    ap.add_argument("--zstd-level", type=int, default=19, help="lossless; 19 = decision D7")
    a = ap.parse_args()
    LIMITS.update(mem_gb=a.mem_limit_gb, min_free_gb=a.min_free_gb, timeout_h=a.timeout_h, zstd_level=a.zstd_level)
    os.makedirs(a.out, exist_ok=True)
    if a.list:
        for split in ("dev", "sealed"):
            g = grid(split); p = os.path.join(a.out, f"scenarios_{split}.csv"); g.to_csv(p, index=False)
            print(split, len(g), "scenarios", sha(p))
        return
    g = grid(a.split).sort_values("expected_attack_pps", ascending=False)
    g.to_csv(os.path.join(a.out, f"scenarios_{a.split}.csv"), index=False)
    with open(os.path.join(a.out, "generator.txt"), "w") as f:
        f.write(f"source {SRC}\nsha256 {sha(SRC)}\nbinary {BIN}\nbinary_sha256 {sha(BIN)}\n"
                f"binary_mtime {time.ctime(os.path.getmtime(BIN))}\n" + ns3_state() +
                f"limits {LIMITS}\nzstd {subprocess.run(['zstd', '--version'], capture_output=True, text=True).stdout.strip()}\n")
    done = set()
    if os.path.exists(os.path.join(a.out, "runs.csv")):
        done = set(pd.read_csv(os.path.join(a.out, "runs.csv")).scenario_id)
    todo = [r for _, r in g.iterrows() if r.scenario_id not in done]
    print(f"{len(todo)} scenarios to run, {a.jobs} at a time", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(run_one, r.to_dict(), a.out): r.scenario_id for r in todo}
        n_failed = 0
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                res = fu.result()
            except Exception as e:
                n_failed += 1
                with _lock:
                    p = os.path.join(a.out, "failed.csv")
                    pd.DataFrame([{"scenario_id": futs[fu], "error": repr(e)[-1500:],
                                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}]).to_csv(
                        p, mode="a", index=False, header=not os.path.exists(p))
                print(f"[{i}/{len(todo)}] FAILED {futs[fu]}: {repr(e)[-300:]}", flush=True)
                continue
            with _lock:
                p = os.path.join(a.out, "runs.csv")
                pd.DataFrame([res]).reindex(columns=LOG_COLUMNS).to_csv(p, mode="a", index=False,
                                                                       header=not os.path.exists(p))
            print(f"[{i}/{len(todo)}] {res['scenario_id']} {res['wall_s']:.0f}s", flush=True)
    print(f"done ({n_failed} failed)", flush=True)


if __name__ == "__main__":
    main()
