#!/usr/bin/env python3
"""Size estimate for NSB-2P captures (METHOD_PLAN §4a, D7). Not a measurement: packets = expected attack packets over the
mean attack duration (5.5 s, U[3,8]) + benign packets per scenario; bytes per packet from the pilots.
    python3 analysis/v2p_size_estimate.py [--benign 200000] [--zb 9] [--rawb 112]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2p_generate as v
ap = argparse.ArgumentParser(); ap.add_argument("--benign", type=float, default=2e5)
ap.add_argument("--zb", type=float, default=9.0); ap.add_argument("--rawb", type=float, default=112.0)
a = ap.parse_args()
CAP, DUR = 50e6, 5.5
for split in ("dev", "sealed"):
    g = v.grid(split)
    gw = a.benign + g.expected_attack_pps * DUR                      # gateway: every packet to the server (before the queue)
    ip_bits = (g.packetSize.fillna(40) + 28) * 8
    sv = a.benign + g.expected_attack_pps.clip(upper=CAP / ip_bits) * DUR   # server: at most the bottleneck rate
    sv[g.attackKind == "syn"] = a.benign + g.expected_attack_pps[g.attackKind == "syn"] * DUR
    for name, s in (("gateway", gw), ("server", sv)):
        print(f"{split:6s} {name:7s} {s.sum()/1e6:7.0f} M packets  compressed {s.sum()*a.zb/1e9:5.1f} GB  "
              f"raw {s.sum()*a.rawb/1e9:6.1f} GB  largest scenario raw {s.max()*a.rawb/1e9:.2f} GB")
