#!/usr/bin/env python3
"""EXP19 §1.2: Kitsune's subset of NSB-2P-sealed by the dev rule (KITSUNE_SUBSET.md: "the final run's subset of sealed
follows the same rule with the same seed"; addendum 2026-11-30: the small-subset rule). Reads the sealed scenario
TABLE only (experiments/nsb2p/scenarios_sealed.csv), never sealed contents.

    python3 analysis/exp19_kitsune_subset.py --out experiments/nsb2p/kitsune_subset_sealed_small.csv

Step 1 (kitsune_subset.py): cells queue x part x attack kind x attacker count, k = 4 per cell, default_rng(20261125),
cells sorted, rows sorted by id within a cell; expected gateway packets = 2e5 + 5.5 x expected attack pps.
Step 2 (kitsune_subset_small.py): eligible <= 3.0 M expected packets; per cell a permutation with
default_rng(20261130); complete rounds within B = 444 packets/s x 2 jobs x 72 h x 3600 x 0.5 (the dev draw's values).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import kitsune_subset as K1  # noqa: E402
import kitsune_subset_small as K2  # noqa: E402

TABLE = os.path.join(REPO, "experiments/nsb2p/scenarios_sealed.csv")
PPS, JOBS = 444.0, 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(TABLE); assert set(d.split) == {"sealed"} and len(d) == 1440
    d["expected_gateway_packets"] = 2e5 + d.expected_attack_pps * 5.5
    rng = np.random.default_rng(K1.SEED); cells = ["queue", "part", "attackKind", "nAttackers"]; picks = []
    for _, g in sorted(d.groupby(cells), key=lambda kv: kv[0]):
        g = g.sort_values("scenario_id"); picks.append(g.iloc[np.sort(rng.choice(len(g), K1.K, replace=False))])
    s = pd.concat(picks)
    s["cell"] = s.queue + "_" + s.part + "_" + s.attackKind + "_" + s.nAttackers.astype(str)
    s["eligible"] = s.expected_gateway_packets <= K2.PMAX
    B = PPS * JOBS * K2.HOURS * 3600 * K2.SAFETY
    rng = np.random.default_rng(K2.RNG)
    order = {c: list(g[g.eligible].scenario_id.to_numpy()[rng.permutation(int(g.eligible.sum()))])
             for c, g in sorted(s.groupby("cell"), key=lambda x: x[0])}
    pk = s.set_index("scenario_id").expected_gateway_packets
    chosen, total, k = [], 0.0, 0
    while True:
        rnd = [o[k] for o in order.values() if len(o) > k]
        if not rnd or total + pk[rnd].sum() > B: break
        chosen += rnd; total += pk[rnd].sum(); k += 1
    out = s[s.scenario_id.isin(chosen)][["scenario_id", *cells, "attackType", "nTcp", "nVoip", "seed", "attackRate",
                                           "packetSize", "synPps", "expected_gateway_packets"]]
    out.to_csv(a.out, index=False)
    print(f"step 1: {len(s)} scenarios; step 2: {k} complete rounds, {len(out)} scenarios, {total / 1e6:.2f} M expected packets")


if __name__ == "__main__":
    main()
