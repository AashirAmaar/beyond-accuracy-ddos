#!/usr/bin/env python3
"""EXP17: the smaller Kitsune subset for the dev final run (author decision 2026-11-30; KITSUNE_SUBSET.md addendum).
The rule below was written and committed before any final fit of EXP16/EXP17 ran; its only measured input is
Kitsune's throughput with one KitNET (a profile on dev scenarios, no score read).

    python3 analysis/baselines/kitsune_subset_small.py --pps <packets/s> --jobs <J> --out experiments/nsb2p/kitsune_subset_dev_small.csv

Rule:
  1. Population: the committed 96-scenario subset (kitsune_subset_dev.csv; 24 cells = queue x part x attack kind x
     attacker-count level).
  2. Scenarios with more than PMAX = 3.0 M expected gateway packets are not eligible (cost; the 21.7 M-packet scenario
     exceeded 3 GB at about 30 % of its packets). Counted per cell and reported.
  3. Order: within each cell (cells sorted), the eligible scenarios in a random permutation, numpy
     default_rng(20261130).
  4. Budget B = pps x J x HOURS x 3600 x SAFETY (HOURS = 72, SAFETY = 0.5 for contention with the other lane), in
     expected gateway packets. Round k adds the k-th scenario of every cell that has one; k = 1, 2, ... while the whole
     round fits in B (only complete rounds; a cell with fewer eligible scenarios contributes what it has).
  5. Coverage is reported per split seed (validation and test units, per part and attack kind); there is no redraw.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

SUBSET = os.path.join(REPO, "experiments/nsb2p/kitsune_subset_dev.csv")
PMAX, HOURS, SAFETY, RNG = 3.0e6, 72, 0.5, 20261130


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pps", type=float, required=True); ap.add_argument("--jobs", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = pd.read_csv(SUBSET)
    s["cell"] = s.queue + "_" + s.part + "_" + s.attackKind + "_" + s.nAttackers.astype(str)
    s["eligible"] = s.expected_gateway_packets <= PMAX
    B = a.pps * a.jobs * HOURS * 3600 * SAFETY
    rng = np.random.default_rng(RNG)
    order = {c: list(g[g.eligible].scenario_id.to_numpy()[rng.permutation(int(g.eligible.sum()))])
             for c, g in sorted(s.groupby("cell"), key=lambda x: x[0])}
    pk = s.set_index("scenario_id").expected_gateway_packets
    chosen, total, k = [], 0.0, 0
    while True:
        rnd = [o[k] for o in order.values() if len(o) > k]
        if not rnd or total + pk[rnd].sum() > B: break
        chosen += rnd; total += pk[rnd].sum(); k += 1
    out = s[s.scenario_id.isin(chosen)].drop(columns=["cell", "eligible"])
    out.to_csv(a.out, index=False)
    print(f"budget {B / 1e6:.1f} M packets (pps {a.pps:.0f} x {a.jobs} jobs x {HOURS} h x {SAFETY}); {k} complete rounds; "
          f"{len(out)} scenarios, {total / 1e6:.2f} M expected packets, ~{total / (a.pps * a.jobs) / 3600:.1f} h at full speed")
    print("not eligible (> 3.0 M packets) per cell:", s[~s.eligible].groupby("cell").size().to_dict())
    print(out.assign(cell=out.queue + "_" + out.part + "_" + out.attackKind + "_" + out.nAttackers.astype(str)).groupby("cell").size().to_string())
    for f in ["nTcp", "attackType", "seed", "attackRate", "packetSize"]:
        print(f, out[f].value_counts(dropna=False).to_dict())
    U = E.load_units(); U = U[U.scenario_id.isin(chosen)]
    rows = []
    for seed in N.SEEDS:
        for role in ("val", "test"):
            u = E.role_units(U, seed, role)
            for (p, k_), g in u.groupby(["part", "attackKind"]):
                rows.append({"seed": seed, "role": role, "part": p, "attackKind": k_, "scenarios": g.scenario_id.nunique(),
                             "attack_units": int(g.y.sum()), "benign_udp_units": int((g.cls == "benign_udp").sum())})
    C = pd.DataFrame(rows); C.to_csv(a.out[:-4] + "_coverage.csv", index=False)
    print(C.pivot_table(index=["seed", "role"], columns=["part", "attackKind"], values="scenarios", fill_value=0).to_string())


if __name__ == "__main__":
    main()
