#!/usr/bin/env python3
"""EXP19 report stage (plan experiments/EXP19_final_sealed.md §3): runs once, after the completeness gate.

    python3 analysis/exp19_report.py --scores <EXP19 final dirs> --eval-units <sealed units> --criteria <nsb2p_criteria dir>
        --audit <card_v2 audit_eval dir> --timing <card_v2_online dir> [--kitsune-pair <dir>] --out <dir> [--seeds ...]

Per split seed (thresholds from the "val" scores of the same fit; metrics on the evaluation target):
  C1 operating point: RF-history's validation recall at 0.5 = r_s, each method's highest threshold with validation
     recall >= r_s (minimum finite score if unreachable); C2: main-part fits (else "all"), threshold at 1% benign FPR
     on the main-part validation units, metrics on the low-load evaluation units. Values are checked against
     nsb2p_criteria's per_seed.csv.
  False alarms per benign flow-hour (§3.2) = false-alarm units / (units of the class / 3600) per benign class, at the
     C1 point (all evaluation units) and at the C2 point (low-load evaluation units).
  Tests (§3.5): family 1 (CARD v2 vs RF-history, Transformer: C1 FPR_udp, C2 recall, C3 BA, C3 FPR_tcp; vs
     count_frozen: C2 recall), family 2 (CARD v2 vs every other method: C1 FPR_udp, C2 recall). Paired t-test over the
     seeds, Holm within the family; cluster bootstrap over the evaluation configuration groups (2,000 replicates,
     default_rng(20261201); groups resampled within each seed; statistic = mean over seeds of the difference).
     Comparisons with Kitsune use the units of its subset for both methods.
  C4 from the timing run; C5 (i) from card_v2's column list, (ii) from the audit (every non-volume column <= 0.90 in
     every seed), probes, low-load lookups; raw - masked for LUCID, Sec-CDAN, Kitsune.
Writes main_table.csv, per_seed_metrics.csv, fa_flow_hour.csv, tests.csv, raw_masked.csv, c5_lookup_max.csv,
criteria_final.json.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
from nsb2p_criteria import RFH, TR, CNT, better, load_scores  # noqa: E402

CARDV2 = "card_v2_calib_none"
R_BOOT, RNG = 2000, 20261201
CNTS = ["n_att", "tp", "n_udp", "fp_udp", "n_tcp", "fp_tcp"]


def counts(flag, u):
    y, c = u.y.to_numpy(), u.cls.to_numpy()
    d = pd.DataFrame({"group": u.group.to_numpy(), "n_att": (y == 1).astype(int), "tp": (flag & (y == 1)).astype(int),
                      "n_udp": (c == "benign_udp").astype(int), "fp_udp": (flag & (c == "benign_udp")).astype(int),
                      "n_tcp": (c == "benign_tcp").astype(int), "fp_tcp": (flag & (c == "benign_tcp")).astype(int)})
    return d.groupby("group")[CNTS].sum()


def metric(K, name):
    """K: (..., 6) count sums in CNTS order."""
    n_att, tp, n_udp, fp_udp, n_tcp, fp_tcp = (K[..., i].astype(float) for i in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        if name == "fpr_udp": return fp_udp / n_udp
        if name == "fpr_tcp": return fp_tcp / n_tcp
        if name == "recall": return tp / n_att
        if name == "ba": return (tp / n_att + 1 - (fp_udp + fp_tcp) / (n_udp + n_tcp)) / 2
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--eval-units", required=True); ap.add_argument("--eval-role", default="test"); ap.add_argument("--eval-name", default="sealed")
    ap.add_argument("--criteria", required=True); ap.add_argument("--audit", required=True); ap.add_argument("--timing", required=True)
    ap.add_argument("--kitsune-pair", default=""); ap.add_argument("--seeds", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    seeds = E.eval_seeds(a)
    U, UE = E.load_units(a.units), E.load_units(a.eval_units)
    S = load_scores(a.scores)
    methods = sorted({k[0] for k in S if k[3] == "val"})
    rows, G = [], {}                         # G[(seed, op, method, restrict)] = per-group counts
    for seed in seeds:
        uv, ue = E.role_units(U, seed, "val"), E.role_units(UE, seed, a.eval_role)
        rv = S[(RFH, "all", seed, "val")].reindex(uv.index)
        r = N.rates(rv.to_numpy(), uv.y.to_numpy(), uv.cls.to_numpy(), np.nextafter(0.5, 1))["recall"]
        flags = {}
        for m in methods:
            sv, se = S[(m, "all", seed, "val")], S[(m, "all", seed, a.eval_name)]
            v, e = uv.loc[sv.index], ue.loc[se.index]
            t = N.thr_recall(sv.to_numpy(), v.y.to_numpy(), r)
            if np.isnan(t): t = np.min(sv[np.isfinite(sv)])
            f1 = se.to_numpy() >= t
            tp = "main" if (m, "main", seed, "val") in S else "all"
            sv2, se2 = S[(m, tp, seed, "val")], S[(m, tp, seed, a.eval_name)]
            v2 = uv.loc[sv2.index]; v2 = v2[v2.part == "main"]
            t2 = N.thr_fpr(sv2.loc[v2.index].to_numpy(), v2.y.to_numpy(), 0.01)
            e2 = ue.loc[se2.index]; e2 = e2[e2.part == "lowload"]
            f2 = se2.loc[e2.index].to_numpy() >= t2
            flags[m] = (pd.Series(f1, index=se.index), pd.Series(f2, index=e2.index))
            K1, K2 = counts(f1, e), counts(f2, e2)
            G[(seed, "C1", m, None)], G[(seed, "C2", m, None)] = K1, K2
            s1, s2 = K1.sum().to_numpy(), K2.sum().to_numpy()
            row = {"seed": seed, "method": m, "thr_c1": t, "thr_c2": t2, "coverage": float(np.isfinite(se.to_numpy()).mean()),
                   "c1_fpr_udp": metric(s1, "fpr_udp"), "c1_fpr_tcp": metric(s1, "fpr_tcp"), "c1_recall": metric(s1, "recall"),
                   "c1_ba": metric(s1, "ba"), "c2_recall": metric(s2, "recall"), "c2_part": tp,
                   "fa_h_udp_c1": metric(s1, "fpr_udp") * 3600, "fa_h_tcp_c1": metric(s1, "fpr_tcp") * 3600,
                   "fa_h_udp_c2_lowload": metric(s2, "fpr_udp") * 3600, "fa_h_tcp_c2_lowload": metric(s2, "fpr_tcp") * 3600,
                   "n_eval_units": len(e)}
            for k, g in e2[e2.y == 1].groupby("attackKind"):
                row[f"c2_recall_{k}"] = float(f2[(e2.y == 1).to_numpy() & (e2.attackKind == k).to_numpy()].mean())
            rows.append(row)
        # CARD v2 restricted to other methods' unit sets (Kitsune's subset)
        fa, fb = flags[CARDV2]
        for m in methods:
            ia, ib = flags[m][0].index, flags[m][1].index
            if len(ia) != len(fa) or len(ib) != len(fb):
                G[(seed, "C1", CARDV2, m)] = counts(fa.loc[ia].to_numpy(), ue.loc[ia])
                G[(seed, "C2", CARDV2, m)] = counts(fb.loc[ib].to_numpy(), ue.loc[ib])
    P = pd.DataFrame(rows); P.to_csv(os.path.join(a.out, "per_seed_metrics.csv"), index=False)
    # cross-check with nsb2p_criteria
    C = pd.read_csv(os.path.join(a.criteria, "per_seed.csv"))
    c1 = C[C.criterion == "C1"].set_index(["seed", "method"]); c2 = C[C.criterion == "C2"].set_index(["seed", "method"])
    pp = P.set_index(["seed", "method"])
    chk = {"c1_fpr_udp": (c1.fpr_udp, pp.c1_fpr_udp), "c1_ba": (c1.ba, pp.c1_ba), "c2_recall": (c2.recall, pp.c2_recall)}
    xcheck = {k: float(np.nanmax(np.abs(x.reindex(y.index).to_numpy() - y.to_numpy()))) for k, (x, y) in chk.items()}
    assert all(v < 1e-9 for v in xcheck.values()), xcheck
    cols = [c for c in P.columns if c not in ("seed", "method", "c2_part", "thr_c1", "thr_c2")]
    T = P.groupby("method")[cols].agg(["mean", "std"])
    T.columns = [f"{c}_{s}" for c, s in T.columns]
    T.to_csv(os.path.join(a.out, "main_table.csv"))
    P[["seed", "method", "fa_h_udp_c1", "fa_h_tcp_c1", "fa_h_udp_c2_lowload", "fa_h_tcp_c2_lowload"]].to_csv(os.path.join(a.out, "fa_flow_hour.csv"), index=False)
    # tests
    fam1 = [(RFH, "C1", "fpr_udp"), (TR, "C1", "fpr_udp"), (RFH, "C2", "recall"), (TR, "C2", "recall"), (RFH, "C1", "ba"),
            (TR, "C1", "ba"), (RFH, "C1", "fpr_tcp"), (TR, "C1", "fpr_tcp"), (CNT, "C2", "recall")]
    fam2 = [(m, op, mt) for m in methods if m not in (CARDV2, RFH, TR) for op, mt in (("C1", "fpr_udp"), ("C2", "recall"))]
    trows = []
    for fam, lst in (("1", fam1), ("2", fam2)):
        for comp, op, mt in lst:
            if comp not in methods: continue
            restrict = comp if (seeds[0], op, CARDV2, comp) in G else None
            dv, dc, boot = [], [], np.zeros(R_BOOT)
            for i, seed in enumerate(seeds):
                Kv, Kc = G[(seed, op, CARDV2, restrict)], G[(seed, op, comp, None)]
                gs = Kc.index.union(Kv.index); Kv, Kc = Kv.reindex(gs, fill_value=0), Kc.reindex(gs, fill_value=0)
                dv.append(metric(Kv.sum().to_numpy(), mt)); dc.append(metric(Kc.sum().to_numpy(), mt))
                rng = np.random.default_rng([RNG, i] if restrict is None else [RNG, i, 1])
                idx = rng.integers(0, len(gs), (R_BOOT, len(gs)))
                W = np.zeros((R_BOOT, len(gs))); np.add.at(W, (np.repeat(np.arange(R_BOOT), len(gs)), idx.ravel()), 1)
                boot += (metric(W @ Kv.to_numpy(), mt) - metric(W @ Kc.to_numpy(), mt)) / len(seeds)
            dv, dc = np.array(dv), np.array(dc); d = dv - dc
            p = float(stats.ttest_rel(dv, dc).pvalue) if len(seeds) > 1 and np.std(d) > 0 else np.nan
            trows.append({"family": fam, "card": CARDV2, "comparator": comp, "criterion": op, "metric": mt,
                          "units": "comparator's subset" if restrict else "all", "card_mean": dv.mean(), "comp_mean": dc.mean(),
                          "diff_mean": d.mean(), "diff_sd": d.std(ddof=1) if len(d) > 1 else np.nan, "t_p": p,
                          "boot_lo": float(np.nanpercentile(boot, 2.5)), "boot_hi": float(np.nanpercentile(boot, 97.5))})
    Tt = pd.DataFrame(trows)
    for fam, g in Tt.groupby("family"):
        ok = g.t_p.notna(); ps = g.t_p[ok].to_numpy(); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
        for rnk, j in enumerate(o):
            run = max(run, min(1.0, (len(ps) - rnk) * ps[j])); adj[j] = run
        Tt.loc[g.index[ok], "t_p_holm"] = adj
    Tt.to_csv(os.path.join(a.out, "tests.csv"), index=False)
    # raw - masked
    rm = []
    for base in ("LUCID", "SecCDAN", "Kitsune"):
        r_, m_ = P[P.method == f"{base}_raw"].set_index("seed"), P[P.method == f"{base}_masked"].set_index("seed")
        if len(r_) and len(m_):
            for c in ("c1_fpr_udp", "c1_ba", "c2_recall"):
                d = (r_[c] - m_[c]).dropna()
                rm.append({"method": base, "metric": c, "raw_mean": r_[c].mean(), "masked_mean": m_[c].mean(),
                           "diff_mean": d.mean(), "diff_sd": d.std(ddof=1), "source": "EXP19 sealed"})
        elif base == "Kitsune" and a.kitsune_pair:
            rm.append({"method": base, "metric": "pair (dev, 2 scenarios)", "source": a.kitsune_pair})
    pd.DataFrame(rm).to_csv(os.path.join(a.out, "raw_masked.csv"), index=False)
    # C4, C5
    tim = json.load(open(os.path.join(a.timing, "summary.json")))
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.audit, f"lookup_{a.eval_role}_*.csv")))], ignore_index=True)
    Pr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.audit, f"probes_{a.eval_role}_*.csv")))], ignore_index=True)
    mx = L.groupby(["column", "input_group", "volume_group"]).agg(ba_max=("ba", "max"), ba_mean=("ba", "mean"),
                                                               ba_lowload_mean=("ba_lowload", "mean")).reset_index()
    mx.sort_values("ba_max", ascending=False).to_csv(os.path.join(a.out, "c5_lookup_max.csv"), index=False)
    import card_v2 as V
    forbidden = {"bytes", "payload", "mean_pkt_size", "rev_bytes", "src", "dst", "sport", "dport", "a", "b", "win", "bin"}
    c5i = not (set(V.ALL) & forbidden) and all(not c.startswith(("frag", "len")) for c in V.ALL)
    nv = L[~L.volume_group]
    c5ii = bool(nv.groupby("seed").ba.max().le(0.90).all()) and L.seed.nunique() == len(seeds)
    g = lambda m, c: P[P.method == m].set_index("seed")[c]
    res = {}
    if all(m in methods for m in (CARDV2, RFH, TR)):
        c, rf, tr = g(CARDV2, "c1_fpr_udp"), g(RFH, "c1_fpr_udp"), g(TR, "c1_fpr_udp")
        ms = lambda x: [float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")]
        res["C1"] = {"pass": better(c, rf) and better(c, tr) and c.mean() <= 0.7 * min(rf.mean(), tr.mean()),
                     "card_v2": ms(c), "rf_history": ms(rf), "transformer": ms(tr)}
        c2 = {m: g(m, "c2_recall") for m in (CARDV2, RFH, TR, CNT) if m in methods}
        res["C2"] = {"pass": CNT in c2 and all(better(c2[CARDV2], c2[m], lower=False) for m in (RFH, TR, CNT)),
                     **{m: ms(v) for m, v in c2.items()},
                     "card_v2_recall_by_kind": {k: ms(g(CARDV2, f"c2_recall_{k}")) for k in ("udp", "syn") if f"c2_recall_{k}" in P}}
        res["C3"] = {"pass": not better(g(RFH, "c1_ba"), g(CARDV2, "c1_ba"), lower=False) and not better(g(RFH, "c1_fpr_tcp"), g(CARDV2, "c1_fpr_tcp")),
                     "ba": {"card_v2": ms(g(CARDV2, "c1_ba")), "rf_history": ms(g(RFH, "c1_ba"))},
                     "fpr_tcp": {"card_v2": ms(g(CARDV2, "c1_fpr_tcp")), "rf_history": ms(g(RFH, "c1_fpr_tcp"))}}
    res["C4"] = {"pass": tim["pass_p99_le_100ms"], "p99_ms": tim["p99_ms"], "p50_ms": tim["p50_ms"], "max_ms": tim["max_ms"],
                 "scenario": tim["scenario"], "windows": tim["windows"], "check": tim.get("check"), "loadavg_before": tim["loadavg_before"]}
    res["C5"] = {"pass": bool(c5i and c5ii), "i_columns": bool(c5i), "ii_every_seed_le_090": c5ii,
                 "ii_max_nonvolume": nv.loc[nv.ba.idxmax(), ["column", "seed", "ba"]].to_dict(),
                 "probes_mean": Pr.groupby("probe").ba.mean().to_dict()}
    res["criteria_sha256"] = __import__("sealed_guard")._criteria_hash(); res["seeds"] = seeds; res["xcheck_vs_nsb2p_criteria"] = xcheck
    json.dump(res, open(os.path.join(a.out, "criteria_final.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
