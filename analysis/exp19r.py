#!/usr/bin/env python3
"""EXP19r (D37, author 2026-12-05; plan experiments/EXP19_final_sealed.md §8): the Transformer's split seed 789 re-scored
on sealed after the sequence-cache fix, and the checks that bound what may change.

    python3 analysis/exp19r.py --out <dir> check_scores --old <EXP19 final_transformer> --new <EXP19r seed-789 run>
        --units <EXP19 units/units.parquet> [--seed 789 --collided-with 456]
    python3 analysis/exp19r.py --out <dir> assemble --old <EXP19 final_transformer> --new <EXP19r seed-789 run> [--seed 789]
    python3 analysis/exp19r.py --out <dir> diff_report --old-report <dir> --new-report <dir> --old-criteria <dir>
        --new-criteria <dir> [--method Transformer]

check_scores (plan §8.3 (a)-(c)), all bitwise:
  (a) the new "val" files of the seed equal the old ones (idx and score), both train parts;
  (b) the old "sealed" file's finite units are exactly the units of the scenarios that the seed's test list shares with
      the colliding seed's list, and the new scores equal the old ones on those units;
  (c) the new "sealed" files cover every unit (no -inf, no NaN) with the old files' idx.
assemble: scores/ = the old run's files of every other seed (copied) + the new run's files of the seed; MANIFEST.tsv
  gives each file's sha256 and source.
diff_report (§8.3 (d)): every cell of the old and new report and criteria outputs is compared as text; a difference is
  allowed only in the Transformer's rows / entries, the C1 and C2 pass fields, and family 1's t_p_holm column.
Each subcommand writes <name>.json with "pass" and exits 1 on a failed check.
"""
import argparse, hashlib, json, os, shutil, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402

M = "Transformer"


def _f(run, tp, seed, role):
    return os.path.join(run, "scores", f"{M}__{tp}__s{seed}__{role}.npz")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def test_ids(units, seed):
    g = pd.Series(units.scenario_id.unique()); r = g.map(N.group_key).map(N.roles(N.load_splits(), seed))
    return sorted(g[(r == "test").to_numpy()])


def check_scores(a):
    out, ok = {}, True
    for tp in ("all", "main"):
        o, n = np.load(_f(a.old, tp, a.seed, "val")), np.load(_f(a.new, tp, a.seed, "val"))
        e = bool(np.array_equal(o["idx"], n["idx"]) and np.array_equal(o["score"], n["score"]))
        out[f"a_val_{tp}_bitwise"] = e; ok &= e
    u = pd.read_parquet(a.units, columns=["scenario_id"])
    ids_s, ids_c = test_ids(u, a.seed), test_ids(u, a.collided_with)
    out["collision_key_equal"] = bool(len(ids_s) == len(ids_c) and ids_s[0] == ids_c[0])
    shared = set(ids_s) & set(ids_c); out["shared_scenarios"] = len(shared); out["test_scenarios"] = len(ids_s)
    for tp in ("all", "main"):
        o, n = np.load(_f(a.old, tp, a.seed, "sealed")), np.load(_f(a.new, tp, a.seed, "sealed"))
        same_idx = bool(np.array_equal(o["idx"], n["idx"])); ok &= same_idx
        fin = np.isfinite(o["score"]); sc = u.scenario_id.reindex(o["idx"]).to_numpy()
        in_shared = np.isin(sc, list(shared))
        b_set = bool(np.array_equal(fin, in_shared))
        b_val = bool(same_idx and np.array_equal(o["score"][fin], n["score"][fin]))
        c = bool(np.isfinite(n["score"]).all())
        out[f"b_{tp}_finite_units_eq_shared_units"] = b_set
        out[f"b_{tp}_shared_bitwise"] = b_val
        out[f"b_{tp}_n_finite_old"] = int(fin.sum()); out[f"b_{tp}_n_units"] = int(len(fin))
        out[f"c_{tp}_idx_equal"] = same_idx; out[f"c_{tp}_all_finite"] = c
        if not b_val and same_idx and fin.any():
            out[f"b_{tp}_max_abs_diff"] = float(np.max(np.abs(o["score"][fin].astype(float) - n["score"][fin].astype(float))))
        ok &= b_set and b_val and c
    out["pass"] = bool(ok)
    return out


def assemble(a):
    d = os.path.join(a.out, "scores"); os.makedirs(d, exist_ok=True); rows = []
    for f in sorted(os.listdir(os.path.join(a.old, "scores"))):
        src = os.path.join(a.old, "scores", f) if f"__s{a.seed}__" not in f else os.path.join(a.new, "scores", f)
        assert os.path.exists(src), src
        shutil.copy2(src, os.path.join(d, f)); h = _sha(os.path.join(d, f)); assert h == _sha(src)
        rows.append({"file": f, "sha256": h, "source": os.path.relpath(src, os.path.dirname(os.path.abspath(a.out)))})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "MANIFEST.tsv"), sep="\t", index=False)
    n_new = sum(f"__s{a.seed}__" in r["file"] for r in rows)
    return {"files": len(rows), "from_new": n_new, "pass": bool(len(rows) == 20 and n_new == 4)}


def _csv_diff(po, pn, key, allowed_row, allowed_col=lambda row, col: False):
    o, n = pd.read_csv(po, dtype=str, keep_default_na=False), pd.read_csv(pn, dtype=str, keep_default_na=False)
    res = {"shape_equal": o.shape == n.shape and list(o.columns) == list(n.columns), "changed_allowed": 0, "changed_not_allowed": []}
    if not res["shape_equal"]: return res
    o, n = o.set_index(key, drop=False), n.set_index(key, drop=False)
    if not o.index.equals(n.index): res["shape_equal"] = False; return res
    for col in o.columns:
        for k in o.index[(o[col] != n[col]).to_numpy()]:
            row = o.loc[k]
            if allowed_row(row) or allowed_col(row, col): res["changed_allowed"] += 1
            else: res["changed_not_allowed"].append([str(k), col, o.at[k, col], n.at[k, col]])
    return res


def _flat(x, p=""):
    if isinstance(x, dict):
        r = {}
        for k, v in x.items(): r.update(_flat(v, f"{p}.{k}" if p else k))
        return r
    return {p: json.dumps(x)}


def _json_diff(po, pn, allowed):
    o, n = _flat(json.load(open(po))), _flat(json.load(open(pn)))
    bad = [[k, o.get(k), n.get(k)] for k in sorted(set(o) | set(n)) if o.get(k) != n.get(k) and not any(k.startswith(p) for p in allowed)]
    return {"changed_allowed": sum(o.get(k) != n.get(k) for k in set(o) | set(n)) - len(bad), "changed_not_allowed": bad}


def diff_report(a):
    m = a.method; isM = lambda r: r.get("method", "") == m
    R, C, Cr, Cn = a.old_report, a.new_report, a.old_criteria, a.new_criteria
    out = {
        "main_table.csv": _csv_diff(f"{R}/main_table.csv", f"{C}/main_table.csv", "method", isM),
        "per_seed_metrics.csv": _csv_diff(f"{R}/per_seed_metrics.csv", f"{C}/per_seed_metrics.csv", ["seed", "method"], isM),
        "fa_flow_hour.csv": _csv_diff(f"{R}/fa_flow_hour.csv", f"{C}/fa_flow_hour.csv", ["seed", "method"], isM),
        "tests.csv": _csv_diff(f"{R}/tests.csv", f"{C}/tests.csv", ["family", "comparator", "criterion", "metric"],
                               lambda r: r["comparator"] == m, lambda r, col: col == "t_p_holm" and r["family"] == "1"),
        "raw_masked.csv": _csv_diff(f"{R}/raw_masked.csv", f"{C}/raw_masked.csv", ["method", "metric"], lambda r: False),
        "c5_lookup_max.csv": _csv_diff(f"{R}/c5_lookup_max.csv", f"{C}/c5_lookup_max.csv", "column", lambda r: False),
        "criteria_final.json": _json_diff(f"{R}/criteria_final.json", f"{C}/criteria_final.json",
                                          ["C1.transformer", "C1.pass", "C2.Transformer", "C2.pass"]),
        "criteria/criteria.json": _json_diff(f"{Cr}/criteria.json", f"{Cn}/criteria.json",
                                             ["C1.transformer", "C1.pass", "C2.Transformer", "C2.pass"]),
    }
    # criteria tables, compared row by row in file order (summary.csv has a two-line header): a changed row must
    # name the Transformer in one of its cells
    for f in ("per_seed.csv", "summary.csv", "by_queue.csv"):
        o = pd.read_csv(f"{Cr}/{f}", dtype=str, keep_default_na=False, header=None)
        n = pd.read_csv(f"{Cn}/{f}", dtype=str, keep_default_na=False, header=None)
        r = {"shape_equal": o.shape == n.shape, "changed_allowed": 0, "changed_not_allowed": []}
        if r["shape_equal"]:
            for i in np.flatnonzero((o != n).any(axis=1).to_numpy()):
                if m in set(o.iloc[i]) and m in set(n.iloc[i]): r["changed_allowed"] += 1
                else: r["changed_not_allowed"].append([int(i), list(o.iloc[i]), list(n.iloc[i])])
        out[f"criteria/{f}"] = r
    out["pass"] = bool(all(v.get("shape_equal", True) and not v["changed_not_allowed"] for v in out.values()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("check_scores"); s2 = sub.add_parser("assemble"); s3 = sub.add_parser("diff_report")
    for s in (s1, s2):
        s.add_argument("--old", required=True); s.add_argument("--new", required=True); s.add_argument("--seed", type=int, default=789)
    s1.add_argument("--units", required=True); s1.add_argument("--collided-with", type=int, default=456)
    for k in ("old-report", "new-report", "old-criteria", "new-criteria"): s3.add_argument(f"--{k}", required=True)
    s3.add_argument("--method", default=M)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    res = {"check_scores": check_scores, "assemble": assemble, "diff_report": diff_report}[a.cmd](a)
    json.dump(res, open(os.path.join(a.out, f"{a.cmd}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:4000])
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
