#!/usr/bin/env python3
"""Criterion 5 (ii) of CRITERIA.md on CARD's own columns, plus the probes reported next to it (EXP16 plan §2.4, D28,
D33; final-run code).

    python3 analysis/card_audit.py --feat-train <dev features> --feat-eval <features> --scenarios-eval <table>
            --seed 42 --eval-role val|test [--mode packets] --out <dir>

Training flow-bins: CARD rows (card_rows.rows) of the dev scenarios whose group has role "train" for the split seed;
evaluation flow-bins: rows of the scenarios of --scenarios-eval whose group has --eval-role (dev validation groups
on dev; sealed test groups in the final run).
  lookup   per column and protocol, EXP09a rule: an evaluation flow-bin whose value (float32 as the model sees it,
           rounded to 9 decimals, NaN its own value) never occurs among the benign training flow-bins of the same
           protocol -> attack; BA over all evaluation flow-bins (label: source is an attacker)
  probes   depth-3 trees, class_weight balanced (D26), fit on a fixed sample of training flow-bins (<= 300 per class
           per scenario, seed 42): each of the 19 window columns alone (D28), protocol only (D21), position = window
           index (C5 "position probe")
Writes lookup.csv (column, group = flow / window / volume per CRITERIA C5, ba, tpr, tnr, n) and probes.csv.
"""
import argparse, os, sys, zlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_rows as CR  # noqa: E402
import nsb2p_common as N  # noqa: E402

SENT = -1e18


def _vals(x):
    return np.round(np.nan_to_num(x.astype(np.float32).astype(np.float64), nan=SENT), 9)


def _train_part(feat, sid, mode, cols):
    r = CR.rows(feat, sid, mode)
    ben = r[r.y == 0]
    seen = {(p, c): np.unique(_vals(ben.loc[ben.proto == p, c].to_numpy())) for p in ben.proto.unique() for c in cols}
    rng = np.random.default_rng([42, zlib.crc32(sid.encode())])
    smp = [g.iloc[rng.choice(len(g), min(300, len(g)), replace=False)] for _, g in r.groupby("cls")]
    return seen, pd.concat(smp)[["proto", "win", "y"] + [c for c in cols if c.startswith("w_")]]


def _eval_part(feat, sid, mode, cols):
    r = CR.rows(feat, sid, mode)
    return r[["proto", "win", "y"] + cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-train", required=True); ap.add_argument("--scenarios-train", default=os.path.join(N.REPO, "experiments/nsb2p/scenarios_dev.csv"))
    ap.add_argument("--feat-eval", required=True); ap.add_argument("--scenarios-eval", required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--eval-role", required=True, choices=["val", "test"])
    ap.add_argument("--mode", default="packets"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    role = N.roles(N.load_splits(), a.seed)
    tr = [s for s in pd.read_csv(a.scenarios_train).scenario_id if role[N.group_key(s)] == "train"]
    ev = [s for s in pd.read_csv(a.scenarios_eval).scenario_id if role[N.group_key(s)] == a.eval_role]
    r0 = CR.rows(a.feat_train, tr[0], a.mode)
    flow, win = CR.feature_cols(r0, a.mode)
    cols = flow + win
    print(f"seed {a.seed}: {len(tr)} training, {len(ev)} evaluation scenarios ({a.eval_role}); {len(cols)} columns", flush=True)
    seen, smp = {}, []
    for i in range(0, len(tr), 64):
        for s, m in Parallel(a.jobs)(delayed(_train_part)(a.feat_train, sid, a.mode, cols) for sid in tr[i:i + 64]):
            for k, v in s.items():
                seen[k] = np.union1d(seen[k], v) if k in seen else v
            smp.append(m)
    smp = pd.concat(smp, ignore_index=True)
    probes = {f"window:{c}": [c] for c in win} | {"protocol_only": ["proto"], "position_window_index": ["win"]}
    trees = {n: DecisionTreeClassifier(max_depth=3, random_state=42, class_weight="balanced").fit(smp[c].fillna(0).to_numpy(), smp.y)
             for n, c in probes.items()}
    cm = {c: np.zeros(4, np.int64) for c in cols}             # tp, fn, fp, tn
    pm = {n: np.zeros(4, np.int64) for n in probes}
    add = lambda acc, y, p: acc.__iadd__(np.array([(p & (y == 1)).sum(), (~p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 0)).sum()]))
    for i in range(0, len(ev), 32):
        for r in Parallel(a.jobs)(delayed(_eval_part)(a.feat_eval, sid, a.mode, cols) for sid in ev[i:i + 32]):
            y = r.y.to_numpy(); pr = r.proto.to_numpy()
            for c in cols:
                v = _vals(r[c].to_numpy()); p = np.ones(len(r), bool)
                for q in np.unique(pr):
                    m = pr == q
                    if (q, c) in seen: p[m] = ~np.isin(v[m], seen[(q, c)])
                add(cm[c], y, p)
            for n, c in probes.items():
                add(pm[n], y, trees[n].predict(r[c].fillna(0).to_numpy()).astype(bool))
        print(f"  evaluated {min(i + 32, len(ev))}/{len(ev)}", flush=True)
    vol = set(CRITERIA_VOLUME)
    def row(name, k):
        tp, fn, fp, tn = k
        return {"column": name, "tpr": tp / max(tp + fn, 1), "tnr": tn / max(fp + tn, 1), "ba": (tp / max(tp + fn, 1) + tn / max(fp + tn, 1)) / 2, "n": int(k.sum())}
    L = pd.DataFrame([row(c, cm[c]) | {"group": "volume" if c in vol else ("window" if c in win else "flow")} for c in cols])
    L.insert(0, "seed", a.seed); L.to_csv(os.path.join(a.out, f"lookup_{a.eval_role}_{a.seed}.csv"), index=False)
    P = pd.DataFrame([row(n, pm[n]) for n in probes]); P.insert(0, "seed", a.seed)
    P.to_csv(os.path.join(a.out, f"probes_{a.eval_role}_{a.seed}.csv"), index=False)
    print(L.sort_values("ba", ascending=False).head(25).round(4).to_string(index=False))
    print(P.sort_values("ba", ascending=False).round(4).to_string(index=False))


# CRITERIA.md C5 (ii) volume group, by column (amended 2026-11-27, D33): share, rate, sequence channels c1, c3, c6, c7,
# c9 and the window load features load_mean, load_max, load_change. Everything else must have lookup BA <= 0.90.
CRITERIA_VOLUME = ["share", "rate"] + [f"seq_{c}_t{j}" for c in ("c1", "c3", "c6", "c7", "c9") for j in range(20)] + \
                  ["w_load_mean", "w_load_max", "w_load_change"]

if __name__ == "__main__":
    main()
