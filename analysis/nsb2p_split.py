#!/usr/bin/env python3
"""EXP16 §2.2: configuration-group splits of NSB-2P and the evaluation-unit table (nsb2p_common).

    python3 analysis/nsb2p_split.py --scenarios experiments/nsb2p/scenarios_dev.csv \
            --feat <capture_features run> --out <dir>

Writes splits.csv (seed, group, part, attackKind, queue, role; to be copied to experiments/nsb2p/splits.csv and
committed before any fit), units.parquet (scenario_id, src, win, y, cls, group, part, attackKind, queue) and
counts.csv (units per class, part and role per seed). Splits depend only on the scenario table, so the final run
reproduces them from the sealed table (same groups) and checks equality with the committed file.
"""
import argparse, os, sys
import pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", required=True); ap.add_argument("--feat", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--ids", default="", help="EXP19: build units for these scenarios only (splits from the whole table)")
    ap.add_argument("--check-splits", action="store_true", help="EXP19: assert the table's splits equal the committed splits.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tab = pd.read_csv(a.scenarios)
    sp = N.make_splits(tab)
    sp.to_csv(os.path.join(a.out, "splits.csv"), index=False)
    if a.check_splits:
        ref = N.load_splits(); key = ["seed", "group"]
        x = sp.sort_values(key).reset_index(drop=True); y = ref.sort_values(key).reset_index(drop=True)[x.columns]
        assert x.equals(y.astype(x.dtypes.to_dict())), "splits of this table differ from experiments/nsb2p/splits.csv"
        print("splits equal to the committed splits.csv", flush=True)
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        assert keep <= set(tab.scenario_id), "ids not in the table"
        tab = tab[tab.scenario_id.isin(keep)]
    print(sp.groupby(["seed", "role"]).size().unstack().to_string())
    u = pd.concat(Parallel(a.jobs)(delayed(N.units)(a.feat, s) for s in tab.scenario_id), ignore_index=True)
    u["group"] = u.scenario_id.map(N.group_key)
    u = u.merge(tab[["scenario_id", "part", "attackKind", "queue"]], on="scenario_id")
    u.to_parquet(os.path.join(a.out, "units.parquet"), index=False)
    c = []
    for seed in N.SEEDS:
        r = u.group.map(N.roles(sp, seed))
        c.append(u.assign(seed=seed, role=r).groupby(["seed", "role", "part", "cls"]).size().rename("units"))
    c = pd.concat(c).reset_index()
    c.to_csv(os.path.join(a.out, "counts.csv"), index=False)
    print(f"units {len(u):,}; attack share {u.y.mean():.4f}")
    print(u.groupby(["part", "cls"]).size().to_string())


if __name__ == "__main__":
    main()
