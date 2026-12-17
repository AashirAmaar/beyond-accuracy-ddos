#!/usr/bin/env python3
"""EXP14: confirm by a run which queue discipline and TCP congestion control the generators use (writing session
2026-11-23). The generators set neither; this checks what ns-3.47 installs at run time.

    python3 analysis/queue_check.py --out results/<run>                 # EXP14 (v1, v2 UDP, v2 SYN)
    python3 analysis/queue_check.py --set nsb2p --out results/dev/<dir>  # EXP15: p1b_v2p --queue fqcodel / fifo100

Runs each existing binary once on its smallest scenario with ns-3 logging enabled (the build profile "default" has
NS3_LOG=ON) and counts constructor calls and the default traffic-control message in the log stream:
  - Ipv4AddressHelper (level_logic): "Installing default traffic control configuration (N device queue(s))"
  - constructors of FqCoDelQueueDisc, FifoQueueDisc, PfifoFastQueueDisc, RedQueueDisc, CoDelQueueDisc (level_function)
  - constructors of TcpCubic, TcpNewReno (logged by component TcpCongestionOps), TcpLinuxReno (level_function)
  - --set nsb2p only: device TxQueue sizes, from "Queue:SetMaxSize" calls (component Queue, level_function); a
    queue's constructor sets the 100-packet default first, so the expected fifo100 pattern is one "1p" call per
    point-to-point device; expected FifoQueueDisc constructors = devices = 2 x (nTcp + nVoip + nVideo + nAttackers) + 2,
    and neither FqCoDelQueueDisc nor the default traffic-control message.
Binaries and sources are unchanged; their sha256 values are recorded. Output: queue_check.csv (one row per scenario and
counter), binaries.txt. Simulation outputs go to a scratch working folder inside the run folder and are deleted.
"""
import argparse, collections, hashlib, os, re, shutil, subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS3 = os.path.realpath(os.path.join(REPO, "siblings/ns-3.47"))
SCENARIOS = [
    ("v1_released", os.path.join(NS3, "build/scratch/ns3.47-hybrid_performance_attack-default"),
     os.path.join(REPO, "siblings/dataset-public/generator/hybrid_performance_attack.cc"),
     ["--nTcp=5", "--nAttackers=100", "--attackRate=500Kbps", "--attackType=constant", "--attackDuration=short",
      "--packetSize=512", "--seed=1", "--scenarioId=qc_v1"]),
    ("v2_udp", os.path.join(NS3, "build/scratch/ns3.47-p1b_v2-default"), os.path.join(REPO, "sim/p1b_v2.cc"),
     ["--nTcp=5", "--nAttackers=100", "--attackKind=udp", "--attackRate=500Kbps", "--attackType=constant",
      "--packetSize=64", "--nVoip=3", "--nVideo=3", "--seed=1", "--scenarioId=qc_v2u"]),
    ("v2_syn", os.path.join(NS3, "build/scratch/ns3.47-p1b_v2-default"), os.path.join(REPO, "sim/p1b_v2.cc"),
     ["--nTcp=5", "--nAttackers=100", "--attackKind=syn", "--synPps=50", "--attackType=constant",
      "--nVoip=3", "--nVideo=3", "--seed=1", "--scenarioId=qc_v2s"]),
]
V2P = (os.path.join(NS3, "build/scratch/ns3.47-p1b_v2p-default"), os.path.join(REPO, "sim/p1b_v2p.cc"))
SMALL_UDP = ["--attackKind=udp", "--nTcp=5", "--nAttackers=10", "--attackRate=150Kbps", "--attackType=constant",
             "--packetSize=64", "--nVoip=3", "--nVideo=3", "--seed=1"]
SMALL_SYN = ["--attackKind=syn", "--nTcp=5", "--nAttackers=10", "--synPps=1", "--attackType=constant",
             "--nVoip=3", "--nVideo=3", "--seed=1"]
NSB2P = [(f"v2p_{k}_{q}", *V2P, [*args, f"--queue={q}", f"--scenarioId=qc_v2p_{k}_{q}"])
         for q in ("fqcodel", "fifo100") for k, args in (("udp", SMALL_UDP), ("syn", SMALL_SYN))]
COMPONENTS = ["Ipv4AddressHelper=level_logic"] + [f"{c}=level_function" for c in (
    "FqCoDelQueueDisc", "FifoQueueDisc", "PfifoFastQueueDisc", "RedQueueDisc", "CoDelQueueDisc",
    "TcpCubic", "TcpCongestionOps", "TcpLinuxReno")]
COUNTERS = {
    "default_tc_installed": re.compile(r"Installing default traffic control configuration"),
    "FqCoDelQueueDisc_ctor": re.compile(r"FqCoDelQueueDisc:FqCoDelQueueDisc\("),
    "FifoQueueDisc_ctor": re.compile(r"FifoQueueDisc:FifoQueueDisc\("),
    "PfifoFastQueueDisc_ctor": re.compile(r"PfifoFastQueueDisc:PfifoFastQueueDisc\("),
    "RedQueueDisc_ctor": re.compile(r"RedQueueDisc:RedQueueDisc\("),
    "CoDelQueueDisc_ctor": re.compile(r"(?<!Fq)CoDelQueueDisc:CoDelQueueDisc\("),
    "TcpCubic_ctor": re.compile(r"TcpCubic:TcpCubic\("),
    "TcpNewReno_ctor": re.compile(r":TcpNewReno\("),
    "TcpLinuxReno_ctor": re.compile(r":TcpLinuxReno\("),
}
COUNTERS_NSB2P = {
    "devqueue_setmax_1p": re.compile(r"Queue:SetMaxSize\(0x[0-9a-f]+, 1p\)"),
    "devqueue_setmax_100p": re.compile(r"Queue:SetMaxSize\(0x[0-9a-f]+, 100p\)"),
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["exp14", "nsb2p"], default="exp14")
    a = ap.parse_args()
    scenarios, comps, counters = SCENARIOS, COMPONENTS, COUNTERS
    if a.set == "nsb2p":
        scenarios, comps, counters = NSB2P, COMPONENTS + ["Queue=level_function"], {**COUNTERS, **COUNTERS_NSB2P}
    os.makedirs(a.out, exist_ok=True)
    rows, info = [], []
    for name, binary, src, args in scenarios:
        work = os.path.join(a.out, "work_" + name)
        os.makedirs(os.path.join(work, "results"), exist_ok=True)
        env = dict(os.environ, NS_LOG=":".join(c + "|prefix_func" for c in comps))
        counts, msgs = collections.Counter(), set()
        p = subprocess.Popen([binary, *args], cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, errors="replace")
        for line in p.stderr:
            for k, rx in counters.items():
                if rx.search(line):
                    counts[k] += 1
                    if k == "default_tc_installed":
                        msgs.add(line.strip()[-60:])
        rc = p.wait()
        for k in counters:
            rows.append(dict(scenario=name, counter=k, count=counts[k]))
        info.append(f"{name}: exit {rc}; binary {binary} sha256 {sha(binary)}; source {src} sha256 {sha(src)}; "
                    f"args {' '.join(args)}; default-TC messages {sorted(msgs)}")
        shutil.rmtree(work)
        print(name, rc, dict(counts), flush=True)
    import csv
    with open(os.path.join(a.out, "queue_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "counter", "count"]); w.writeheader(); w.writerows(rows)
    open(os.path.join(a.out, "binaries.txt"), "w").write("\n".join(info) + "\n")


if __name__ == "__main__":
    main()
