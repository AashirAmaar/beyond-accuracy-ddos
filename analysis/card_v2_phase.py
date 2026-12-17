#!/usr/bin/env python3
"""EXP16c: phase-cue checks of CARD v2 on dev validation (plan experiments/EXP16c_card_v2_phase.md; author request
2026-12-01). Validation units only; never dev test.

    python3 analysis/card_v2_phase.py --scores <run dir> [...] --criteria <nsb2p_criteria --eval-role val dir> --out <dir>

(a) Per split seed, each method's C1 threshold on validation (the criteria code's rule: RF-history's recall at p > 0.5
    is the target, highest threshold with validation recall >= target, minimum finite score if unreachable); the
    validation units split by attack phase of their window (card_v2.phase_of: pre / during / post); per stratum the
    benign-UDP FPR, benign-TCP FPR and attack recall with their unit counts -> strata.csv, strata_summary.csv.
(b), (c) and the verdict rule of plan §3 from the criteria run's per_seed.csv and the strata -> verdict.json.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_v2 as V  # noqa: E402
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
from nsb2p_criteria import RFH, TR, CNT, better, load_scores  # noqa: E402

V2, NOWIN, NOPOP, NOCOH, RFPH, RF = "card_v2_calib_none", "v2n_nowin", "v2n_nopop", "v2n_nocoh", "v2n_RF_PH", "v2n_RF"
STRATA = {0: "pre", 1: "during", 2: "post"}


def strata(S, U, out):
    ph = V.phase_table(V.FEAT, sorted(U.scenario_id.unique()))
    sid = U.scenario_id.astype(str)
    U = U.assign(stratum=V.phase_of(sid.map(ph.attack_start).to_numpy(float), sid.map(ph.attack_stop).to_numpy(float), U.win.to_numpy()))
    ph.to_csv(os.path.join(out, "attack_schedule.csv"))
    methods = sorted({k[0] for k in S if k[1] == "all" and k[3] == "val"})
    rows = []
    for seed in N.SEEDS:
        uv = E.role_units(U, seed, "val")
        rv = S[(RFH, "all", seed, "val")].reindex(uv.index)
        r = N.rates(rv.to_numpy(), uv.y.to_numpy(), uv.cls.to_numpy(), np.nextafter(0.5, 1))["recall"]
        for m in methods:
            if (m, "all", seed, "val") not in S: continue
            sv = S[(m, "all", seed, "val")]; v = uv.loc[sv.index]
            t = N.thr_recall(sv.to_numpy(), v.y.to_numpy(), r)
            if np.isnan(t): t = np.min(sv[np.isfinite(sv)])
            for k, g in v.groupby("stratum"):
                f = (sv.loc[g.index].to_numpy() >= t); c = g.cls.to_numpy(); y = g.y.to_numpy()
                n = lambda msk: int(msk.sum())
                rows.append({"seed": seed, "method": m, "stratum": STRATA[k], "thr": t,
                             "fpr_udp": f[c == "benign_udp"].mean() if n(c == "benign_udp") else np.nan, "n_udp": n(c == "benign_udp"),
                             "fp_udp": n(f & (c == "benign_udp")),
                             "fpr_tcp": f[c == "benign_tcp"].mean() if n(c == "benign_tcp") else np.nan, "n_tcp": n(c == "benign_tcp"),
                             "recall": f[y == 1].mean() if n(y == 1) else np.nan, "n_attack": n(y == 1)})
    P = pd.DataFrame(rows); P.to_csv(os.path.join(out, "strata.csv"), index=False)
    Sm = P.groupby(["stratum", "method"])[["fpr_udp", "fp_udp", "n_udp", "fpr_tcp", "recall", "n_attack"]].agg(["mean", "std"])
    Sm.to_csv(os.path.join(out, "strata_summary.csv"))
    return P


def passes(C, m):
    """CRITERIA C1-C3 pass rules (nsb2p_criteria.py) for method m on the criteria run's per_seed table."""
    g = lambda mm, c, col: C[(C.method == mm) & (C.criterion == c)].set_index("seed")[col]
    c1, rf, tr = g(m, "C1", "fpr_udp"), g(RFH, "C1", "fpr_udp"), g(TR, "C1", "fpr_udp")
    p1 = better(c1, rf) and better(c1, tr) and c1.mean() <= 0.7 * min(rf.mean(), tr.mean())
    c2 = {k: g(k, "C2", "recall") for k in (m, RFH, TR, CNT)}
    p2 = all(better(c2[m], c2[k], lower=False) for k in (RFH, TR, CNT))
    p3 = not better(g(RFH, "C1", "ba"), g(m, "C1", "ba"), lower=False) and not better(g(RFH, "C1", "fpr_tcp"), g(m, "C1", "fpr_tcp"))
    ms = lambda x: [float(x.mean()), float(x.std(ddof=1))]
    return {"C1": bool(p1), "C2": bool(p2), "C3": bool(p3), "c1_fpr_udp": ms(c1), "c2_recall": ms(c2[m]),
            "c2_recall_syn": ms(g(m, "C2", "recall_syn")), "c3_ba": ms(g(m, "C1", "ba")), "c3_fpr_tcp": ms(g(m, "C1", "fpr_tcp"))}


def verdict(C, P, out):
    arms = sorted(set(C.method) & ({V2, NOWIN, NOPOP, NOCOH, RFPH, RF, "card_v2"} | {m for m in C.method if m.startswith("v2n_")}))
    res = {"arms": {m: passes(C, m) for m in arms}}
    d = P[P.stratum == "during"]
    dv, dr = d[d.method == V2].set_index("seed").fpr_udp, d[d.method == RFH].set_index("seed").fpr_udp
    both0 = bool((dv == 0).all() and (dr == 0).all())
    res["a_during"] = {"v2": [float(dv.mean()), float(dv.std())], "rf_history": [float(dr.mean()), float(dr.std())],
                       "v2_better": better(dv, dr), "inconclusive": both0}
    g = lambda mm, c, col: C[(C.method == mm) & (C.criterion == c)].set_index("seed")[col]
    within = lambda a, b: bool(abs(a.mean() - b.mean()) <= max(a.std(ddof=1), b.std(ddof=1)))
    match = within(g(RFPH, "C1", "fpr_udp"), g(V2, "C1", "fpr_udp")) and within(g(RFPH, "C2", "recall"), g(V2, "C2", "recall"))
    res["b_oracle_matches_v2"] = match
    r1 = res["arms"][NOWIN]; rule1 = r1["C1"] and r1["C2"] and r1["C3"]
    rule2 = res["a_during"]["v2_better"] or both0
    if not rule1: v = "not shown to survive (depends on the window columns)"
    elif rule2 and not match: v = "survives"
    else: v = "partly phase-dependent"
    res["rule"] = {"1_nowin_passes_C1_C3": rule1, "2_during_v2_better_or_inconclusive": rule2, "3_oracle_does_not_match": not match}
    res["verdict"] = v
    for arm in ("v2n_noC", "v2n_noshared"):          # plan §5 (addendum): v2 without C; without C and window columns
        if arm not in set(C.method): continue
        a_ = res["arms"].get(arm) or passes(C, arm); res["arms"][arm] = a_
        dn = d[d.method == arm].set_index("seed").fpr_udp
        z = bool((dn == 0).all() and (dr == 0).all())
        r1, r2 = a_["C1"] and a_["C2"] and a_["C3"], better(dn, dr) or z
        res[f"addendum_{arm}"] = {"passes_C1_C3": r1, "during_fpr_udp": [float(dn.mean()), float(dn.std())],
                                  "during_better_than_rf_history": better(dn, dr), "during_inconclusive": z,
                                  "verdict": "C not needed" if (r1 and r2) else ("partly" if r1 else "C needed")}
    json.dump(res, open(os.path.join(out, "verdict.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--criteria", required=True)
    ap.add_argument("--units", default=E.DEV_UNITS); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    U = E.load_units(a.units)
    P = strata(load_scores(a.scores), U, a.out)
    print(pd.read_csv(os.path.join(a.out, "strata_summary.csv"), header=[0, 1], index_col=[0, 1]).round(4).to_string())
    verdict(pd.read_csv(os.path.join(a.criteria, "per_seed.csv")), P, a.out)


if __name__ == "__main__":
    main()
