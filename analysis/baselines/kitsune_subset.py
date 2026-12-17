#!/usr/bin/env python3
"""Draw the Kitsune subset of NSB-2P-dev as fixed in experiments/nsb2p/KITSUNE_SUBSET.md (decision D14).

    python3 analysis/baselines/kitsune_subset.py --out experiments/nsb2p/kitsune_subset_dev.csv

Reads only the dev scenario table (never sealed contents). 24 cells (queue x part x attack kind x attacker-count
level), k = 4 per cell, simple random sampling, numpy default_rng(20261125), cells in sorted order. Prints the
expected gateway packets (as v2p_size_estimate.py: 200,000 benign + expected attack packets over 5.5 s) and the
Kitsune CPU-hours at 2,566 packets/s.
"""
import argparse, hashlib, os
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TABLE = os.path.join(REPO, "experiments/nsb2p/scenarios_dev.csv")
TABLE_SHA = "db7337af23a4ccc02e8425bc54bb831ab4dda9ae15c5f4f7af1e995f45b78fb0"
SEED, K, PPS = 20261125, 4, 2566.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert hashlib.sha256(open(TABLE, "rb").read()).hexdigest() == TABLE_SHA, "dev scenario table changed"
    d = pd.read_csv(TABLE)
    assert set(d.split) == {"dev"}
    d["expected_gateway_packets"] = 2e5 + d.expected_attack_pps * 5.5
    rng = np.random.default_rng(SEED)
    cells = ["queue", "part", "attackKind", "nAttackers"]
    picks = []
    for key, g in sorted(d.groupby(cells), key=lambda kv: kv[0]):
        g = g.sort_values("scenario_id")
        picks.append(g.iloc[np.sort(rng.choice(len(g), K, replace=False))])
    s = pd.concat(picks)
    s[["scenario_id", *cells, "attackType", "nTcp", "nVoip", "seed", "attackRate", "packetSize", "synPps",
       "expected_gateway_packets"]].to_csv(a.out, index=False)
    tot = s.expected_gateway_packets.sum()
    print(f"{len(s)} scenarios from {d.groupby(cells).ngroups} cells; expected gateway packets {tot/1e6:.1f} M; "
          f"Kitsune about {tot/PPS/3600:.1f} CPU-hours at {PPS:.0f} packets/s")
    for c in ["attackType", "nTcp", "nVoip", "seed"]:
        print(c, s[c].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
