#!/usr/bin/env python3
"""Criteria 1-3 of experiments/nsb2p/CRITERIA.md and the secondary unit tables, from the unit-score files of the final
fits (nsb2p_eval.final: scores/<method>__<train part>__s<seed>__<role>.npz). Final-run code: on dev the evaluation
role is "test" of the dev scenarios (the rehearsal, D30: a pipeline check, not used for any decision); in EXP19 it
is the sealed test scenarios.

    python3 analysis/nsb2p_criteria.py --scores <run dir> [<run dir> ...] --eval-role test --out <dir>

Per split seed s (all from validation units of s, metrics on evaluation units of s):
  C1  r_s = recall of RF-history (all parts) on validation units when flagged at p > 0.5; every method's threshold =
      the highest one with validation recall >= r_s; metric: benign-UDP FPR on the evaluation units.
  C2  main-part fits ("main"; unsupervised methods have one fit, "all"): threshold at 1% benign FPR on the main-part
      validation units; metric: attack recall on the low-load evaluation units (and per attack kind).
  C3  at the C1 operating points: balanced accuracy and benign-TCP FPR (CARD vs RF-history).
Pass rules (CRITERIA B.3, C1-C3): "better by more than one seed SD" = the difference of the means exceeds the larger
of the two SDs. Writes per_seed.csv (every method, criterion, seed), summary.csv (mean, SD), criteria.json (pass or
fail with the numbers) and by_queue.csv (C1 metric per queue arm, D18).
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

CARD, RFH, TR, CNT = "card", "RF-history_nolen", "Transformer", "count_frozen"


class _Lazy(dict):
    """key -> score file; the Series is read when used (2026-11-30: holding all ~480 files at once exceeded 6.5 GB).
    Same values as reading them all up front."""
    def __getitem__(self, k):
        z = np.load(dict.__getitem__(self, k))
        return pd.Series(z["score"].astype(float), index=z["idx"])


def load_scores(dirs):
    S = _Lazy()
    for d in dirs:
        for f in glob.glob(os.path.join(d, "scores", "*.npz")):
            m, tp, s, role = re.match(r"(.+)__(all|main)__s(\d+)__(\w+)\.npz", os.path.basename(f)).groups()
            dict.__setitem__(S, (m, tp, int(s), role), f)
    return S


def better(a, b, lower=True):
    """a better than b by more than one seed SD (B.3)."""
    d = (b.mean() - a.mean()) if lower else (a.mean() - b.mean())
    return bool(d > max(a.std(ddof=1), b.std(ddof=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--eval-role", default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--card", default=CARD, help="method held to the pass rules (default card; EXP16b: card_v2 on validation)")
    ap.add_argument("--eval-units", default="", help="EXP19: units table of the evaluation scenarios (sealed); their "
                    "groups with --eval-role are the evaluation units; score files of target --eval-name")
    ap.add_argument("--eval-name", default="", help="EXP19: score-file target name of the evaluation scenarios (sealed)")
    ap.add_argument("--seeds", default="", help="comma-separated split seeds (default all five; EXP19 mock: 42)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    U = E.load_units(a.units)
    UE = E.load_units(a.eval_units) if a.eval_units else U
    tgt = a.eval_name or a.eval_role
    S = load_scores(a.scores)
    methods = sorted({k[0] for k in S})
    rows, qrows = [], []
    for seed in (E.eval_seeds(a) if a.seeds else N.SEEDS):
        uv, ue = E.role_units(U, seed, "val"), E.role_units(UE, seed, a.eval_role)
        rv = S[(RFH, "all", seed, "val")].reindex(uv.index)
        r = N.rates(rv.to_numpy(), uv.y.to_numpy(), uv.cls.to_numpy(), np.nextafter(0.5, 1))["recall"]
        for m in methods:
            if (m, "all", seed, "val") not in S: continue
            sv, se = S[(m, "all", seed, "val")], S[(m, "all", seed, tgt)]
            v, e = uv.loc[sv.index], ue.loc[se.index]                 # Kitsune: its subset's units only
            t = N.thr_recall(sv.to_numpy(), v.y.to_numpy(), r)
            if np.isnan(t): t = np.min(sv[np.isfinite(sv)])
            x = N.rates(se.to_numpy(), e.y.to_numpy(), e.cls.to_numpy(), t)
            rows.append({"seed": seed, "method": m, "criterion": "C1", "r_target": r, "thr": t, "fpr_udp": x["fpr_udp"],
                         "fpr_tcp": x["fpr_tcp"], "ba": x["ba"], "recall": x["recall"],
                         "coverage": float(np.isfinite(se.to_numpy()).mean()), "n_eval": len(e)})
            for q, g in e.groupby("queue"):
                y = N.rates(se.loc[g.index].to_numpy(), g.y.to_numpy(), g.cls.to_numpy(), t)
                qrows.append({"seed": seed, "method": m, "queue": q, "fpr_udp": y["fpr_udp"], "fpr_tcp": y["fpr_tcp"], "recall": y["recall"]})
            tp = "main" if (m, "main", seed, "val") in S else "all"
            sv, se = S[(m, tp, seed, "val")], S[(m, tp, seed, tgt)]
            v = uv.loc[sv.index]; v = v[v.part == "main"]
            t2 = N.thr_fpr(sv.loc[v.index].to_numpy(), v.y.to_numpy(), 0.01)
            e = ue.loc[se.index]; e = e[(e.part == "lowload")]
            row = {"seed": seed, "method": m, "criterion": "C2", "train_part": tp, "thr": t2,
                   "recall": float((se.loc[e.index][e.y == 1] >= t2).mean()),
                   "fpr_benign_lowload": float((se.loc[e.index][e.y == 0] >= t2).mean())}
            for k, g in e[e.y == 1].groupby("attackKind"):
                row[f"recall_{k}"] = float((se.loc[g.index] >= t2).mean())
            rows.append(row)
    P = pd.DataFrame(rows); P.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)
    pd.DataFrame(qrows).to_csv(os.path.join(a.out, "by_queue.csv"), index=False)
    cols = ["fpr_udp", "fpr_tcp", "ba", "recall", "coverage", "recall_udp", "recall_syn", "fpr_benign_lowload"]
    Sm = P.groupby(["criterion", "method"])[[c for c in cols if c in P]].agg(["mean", "std"])
    Sm.to_csv(os.path.join(a.out, "summary.csv"))
    g = lambda m, c, col: P[(P.method == m) & (P.criterion == c)].set_index("seed")[col]
    res = {}
    CD = a.card
    if all(m in methods for m in (CD, RFH, TR)):
        c, rf, tr = g(CD, "C1", "fpr_udp"), g(RFH, "C1", "fpr_udp"), g(TR, "C1", "fpr_udp")
        res["C1"] = {"pass": better(c, rf) and better(c, tr) and c.mean() <= 0.7 * min(rf.mean(), tr.mean()),
                     "card": [c.mean(), c.std()], "rf_history": [rf.mean(), rf.std()], "transformer": [tr.mean(), tr.std()]}
        c2 = {m: g(m, "C2", "recall") for m in (CD, RFH, TR, CNT) if m in methods}
        res["C2"] = {"pass": all(better(c2[CD], c2[m], lower=False) for m in (RFH, TR, CNT) if m in c2) and CNT in c2,
                     **{m: [v.mean(), v.std()] for m, v in c2.items()}}
        ba_c, ba_r = g(CD, "C1", "ba"), g(RFH, "C1", "ba"); ft_c, ft_r = g(CD, "C1", "fpr_tcp"), g(RFH, "C1", "fpr_tcp")
        res["C3"] = {"pass": not better(ba_r, ba_c, lower=False) and not better(ft_r, ft_c),
                     "ba_card": [ba_c.mean(), ba_c.std()], "ba_rf_history": [ba_r.mean(), ba_r.std()],
                     "fpr_tcp_card": [ft_c.mean(), ft_c.std()], "fpr_tcp_rf_history": [ft_r.mean(), ft_r.std()]}
    json.dump(res, open(os.path.join(a.out, "criteria.json"), "w"), indent=1, default=float)
    print(Sm.round(4).to_string()); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
