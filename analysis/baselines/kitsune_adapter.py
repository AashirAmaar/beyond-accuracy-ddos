#!/usr/bin/env python3
"""EXP17 adapter: NSB-2P captures -> Kitsune input TSV (official Kitsune-py, external/kitsune, commit 7c8ea51).

    python3 analysis/baselines/kitsune_adapter.py --sim <run>/sim --ids <ids.txt> --out <dir> [--view gateway]
            [--masked]

Kitsune's FeatureExtractor parses a pcap by calling tshark into "<pcap>.tsv" (19 fields, header line) and reads that
TSV; a path ending in .tsv is read directly. This adapter writes the same TSV from our captures with the streaming
reader (nsb2p_pcap; sealed guard on every open), so the compressed captures need not be decompressed and tshark's
memory growth on 26 M-packet captures is avoided. In raw mode the TSV equals tshark's byte for byte (checked by
--check on pilot captures).

Output per scenario: <id>_<view>[_masked].tsv and <id>_<view>[_masked].json with the packet count and the grace
period of decision D15: every packet before t = 2.0 s (the earliest possible attack start; no label information);
FM grace = first 10% of those packets, AD grace = the rest. Labels for scoring come from the window file and are
not in the TSV.

Masked input (decision D16, METHOD_PLAN §4c): frame.len replaced by the constant 1 (Kitsune's size statistics
become packet-count statistics) and non-first IP fragments dropped (a datagram is represented by its first
fragment), so neither packet length nor fragmentation reaches Kitsune.
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nsb2p_pcap as P  # noqa: E402

FIELDS = ["frame.time_epoch", "frame.len", "eth.src", "eth.dst", "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport",
          "udp.srcport", "udp.dstport", "icmp.type", "icmp.code", "arp.opcode", "arp.src.hw_mac", "arp.src.proto_ipv4",
          "arp.dst.hw_mac", "arp.dst.proto_ipv4", "ipv6.src", "ipv6.dst"]       # FeatureExtractor.pcap2tsv_with_tshark
GRACE_T, FM_SHARE = 2.0, 0.10


def _lines(r, view, masked):
    if masked:
        r = r[r["frag_off"] == 0]
    l4 = P.l4_present(r)
    tcp, udp, icmp = l4 & (r["proto"] == 6), l4 & (r["proto"] == 17), l4 & (r["proto"] == 1)
    us = np.round(r["ts"] * 1e6).astype(np.int64)
    flen = np.ones(len(r), np.int64) if masked else r["ip_len"].astype(np.int64) + (2 if view == "server" else 0)
    out = []
    for i in range(len(r)):
        sp = str(r["sport"][i]); dp = str(r["dport"][i])
        out.append("\t".join([f"{us[i] // 1000000}.{us[i] % 1000000:06d}000", str(flen[i]), "", "",
                              P.ip_str(r["src"][i]), P.ip_str(r["dst"][i]),
                              sp if tcp[i] else "", dp if tcp[i] else "", sp if udp[i] else "", dp if udp[i] else "",
                              str(r["icmp_type"][i]) if icmp[i] else "", "", "", "", "", "", "", "", ""]))
    return out, r["ts"]


def write_tsv(cap, dst, view, masked):
    n = grace = 0
    with open(dst + ".tmp", "w") as f:
        f.write("\t".join(FIELDS) + "\n")
        for r in P.read(cap):
            lines, ts = _lines(r, view, masked)
            if lines: f.write("\n".join(lines) + "\n")
            n += len(lines); grace += int((ts < GRACE_T).sum())
    os.replace(dst + ".tmp", dst)
    fm = int(round(grace * FM_SHARE))
    return {"packets": n, "grace_packets_before_2s": grace, "FM_grace_period": fm, "AD_grace_period": grace - fm,
            "view": view, "masked": masked}


def check(cap, n=100000):
    """Raw-mode TSV vs tshark's (Kitsune's own command), first n packets, after tshark's header."""
    view = "server" if "_server" in cap else "gateway"
    fields = " ".join(f"-e {x}" for x in FIELDS)
    t = subprocess.run(f"zstd -dc '{cap}' | tshark -r - -c {n} -T fields {fields} -E header=y -E occurrence=f",
                       shell=True, capture_output=True, text=True).stdout.splitlines()
    ours = ["\t".join(FIELDS)]
    for r in P.read(cap):
        ours += _lines(r, view, False)[0]
        if len(ours) > n: break
    ours = ours[:len(t)]
    same = sum(a == b for a, b in zip(t, ours))
    bad = [(a, b) for a, b in zip(t, ours) if a != b][:3]
    return len(t), same, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim"); ap.add_argument("--ids"); ap.add_argument("--out")
    ap.add_argument("--view", default="gateway", choices=["gateway", "server"]); ap.add_argument("--masked", action="store_true")
    ap.add_argument("--check", nargs="*", help="compare raw-mode TSV with tshark on these captures")
    a = ap.parse_args()
    if a.check:
        for c in a.check:
            n, same, bad = check(c); print(os.path.basename(c), f"{same}/{n} lines identical", bad or "")
        return
    os.makedirs(a.out, exist_ok=True)
    for sid in [l.strip() for l in open(a.ids) if l.strip()]:
        cap, _ = P.scenario_files(a.sim, sid, a.view)
        stem = os.path.join(a.out, f"{sid}_{a.view}" + ("_masked" if a.masked else ""))
        if os.path.exists(stem + ".json"): continue
        info = write_tsv(cap, stem + ".tsv", a.view, a.masked)
        json.dump(info, open(stem + ".json", "w"), indent=1); print(sid, info, flush=True)


if __name__ == "__main__":
    main()
