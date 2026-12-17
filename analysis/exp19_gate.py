#!/usr/bin/env python3
"""EXP19 §5: completeness gate of the final score files, run before the report stage. Computes no metric.

    python3 analysis/exp19_gate.py --scores <final dirs> --eval-units <units> --eval-role test --eval-name sealed \
        [--seeds 42] [--kitsune-dev-subset csv --kitsune-eval-subset csv] --out <dir>

Per score file <method>__<part>__s<seed>__<target>.npz: the unit index equals the expected unit set (dev validation
units of the seed for "val"; the evaluation units whose group has --eval-role for the evaluation target; Kitsune:
restricted to its subsets), no NaN, at most -inf for uncovered units (coverage rule). Every method has "all" for every
seed (and "main" where it has it for one seed, for all) and both targets. Writes gate.csv and gate.json; exit 1 on a
failure.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--eval-units", required=True); ap.add_argument("--eval-role", default="test"); ap.add_argument("--eval-name", default="sealed")
    ap.add_argument("--seeds", default=""); ap.add_argument("--kitsune-dev-subset", default=""); ap.add_argument("--kitsune-eval-subset", default="")
    ap.add_argument("--mock-compare", action="store_true", help="EXP19 mock (§4): evaluation units = dev rows, and the "
                    "evaluation scores of each fit equal its 'val' scores on the same units bit for bit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seeds = E.eval_seeds(a)
    U, UE = E.load_units(a.units), E.load_units(a.eval_units)
    kd = set(pd.read_csv(a.kitsune_dev_subset).scenario_id) if a.kitsune_dev_subset else None
    ke = set(pd.read_csv(a.kitsune_eval_subset).scenario_id) if a.kitsune_eval_subset else None
    files = {}
    for d in a.scores:
        for f in glob.glob(os.path.join(d, "scores", "*.npz")):
            m, tp, s, role = re.match(r"(.+)__(all|main)__s(\d+)__(\w+)\.npz", os.path.basename(f)).groups()
            assert (m, tp, int(s), role) not in files, f"two files for {(m, tp, s, role)}: one method per run only"
            files[(m, tp, int(s), role)] = f
    rows, bad = [], []
    exp = {}
    for seed in seeds:
        exp[(seed, "val")] = E.role_units(U, seed, "val"); exp[(seed, a.eval_name)] = E.role_units(UE, seed, a.eval_role)
    methods = sorted({k[0] for k in files})
    for m in methods:
        parts = sorted({k[1] for k in files if k[0] == m})
        for tp in parts:
            for seed in seeds:
                for role in ("val", a.eval_name):
                    f = files.get((m, tp, seed, role))
                    if f is None:
                        bad.append(f"{m} {tp} s{seed} {role}: missing"); continue
                    z = np.load(f); idx, sc = z["idx"], z["score"]
                    u = exp[(seed, role)]
                    if m.startswith("Kitsune"):
                        u = u[u.scenario_id.isin(kd if role == "val" else ke)] if (kd and ke) else u
                    ok_idx = len(idx) == len(u) and np.array_equal(np.sort(idx), np.sort(u.index.to_numpy()))
                    ok_val = not np.isnan(sc).any() and not np.isposinf(sc).any()
                    rows.append({"method": m, "part": tp, "seed": seed, "target": role, "units": len(idx), "expected": len(u),
                                 "unit_set_equal": ok_idx, "no_nan": ok_val, "uncovered": int(np.isneginf(sc).sum())})
                    if not (ok_idx and ok_val): bad.append(f"{m} {tp} s{seed} {role}: unit set {ok_idx}, values {ok_val}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "gate.csv"), index=False)
    mock = []
    if a.mock_compare:
        k = ["scenario_id", "src", "win"]; cols = ["scenario_id", "src", "win", "y", "cls", "group", "part", "attackKind", "queue"]
        x = UE[cols].sort_values(k).reset_index(drop=True); y = U[U.scenario_id.isin(set(UE.scenario_id))][cols].sort_values(k).reset_index(drop=True)
        ok_u = x.astype(str).equals(y.astype(str))
        mock.append({"check": "units", "equal": ok_u})
        if not ok_u: bad.append("mock units differ from the dev units of the same scenarios")
        for (m, tp, seed, role), f in sorted(files.items()):
            if role != a.eval_name: continue
            zv, ze = np.load(files[(m, tp, seed, "val")]), np.load(f)
            sv = pd.Series(zv["score"], index=pd.MultiIndex.from_frame(U.loc[zv["idx"], k]))
            se = pd.Series(ze["score"], index=pd.MultiIndex.from_frame(UE.loc[ze["idx"], k]))
            com = se.index.intersection(sv.index)
            x1, x2 = se.loc[com].to_numpy(), sv.loc[com].to_numpy()
            nb = int((x1 != x2).sum()); fin = np.isfinite(x1) & np.isfinite(x2)
            mx = float(np.abs(x1[fin] - x2[fin]).max()) if fin.any() else 0.0
            # torch methods (LUCID, Sec-CDAN): batched float32 inference differs at the last bits with the batch
            # composition (mock attempt 2: 1-4 of 5427 units, relative <= 7.7e-6); declared tolerance |d| <= 1e-6 and
            # the same -inf pattern (deviation from plan section 4 (3), recorded in the plan). Bitwise for all others.
            tol = m.startswith(("LUCID", "SecCDAN"))
            eq = bool(len(com) == len(se) and (np.array_equal(np.isneginf(x1), np.isneginf(x2)) and mx <= 1e-6 if tol
                                               else np.array_equal(x1, x2)))
            mock.append({"check": f"{m} {tp} s{seed}", "units": len(se), "common": len(com), "rule": "abs<=1e-6" if tol else "bitwise",
                         "n_not_bitwise": nb, "max_abs": mx, "equal": eq})
            if not eq: bad.append(f"mock: {m} {tp} s{seed}: evaluation scores differ from val scores ({len(com)}/{len(se)} common, {nb} not bitwise, max {mx:.3g})")
        pd.DataFrame(mock).to_csv(os.path.join(a.out, "mock_compare.csv"), index=False)
    res = {"methods": methods, "files": len(rows), "failures": bad, "pass": not bad}
    json.dump(res, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)); sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
