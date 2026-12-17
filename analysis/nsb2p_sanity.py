#!/usr/bin/env python3
"""Sanity check of the masked packet-level baselines on dev (author request 2026-12-01; not a criteria run, no
decision uses it). Two parts:

    python3 analysis/nsb2p_sanity.py --out <dir> --scores <final run dirs ...> --ids <scenario ids ...>

inputs  For each adapter, on the given dev scenarios: the per-packet features of the raw and the masked path on the
        same packets (first fragments and unfragmented packets, frag_off == 0), and which feature columns differ;
        the packets the masked path drops (non-first fragments) by sender role. Sec-CDAN: the adapter's biflow tables
        raw vs masked, per column, on the biflows present in both. Entropy reads only 100-ms packet counts (no masked
        variant). -> inputs.csv, dropped.csv
scores  Per method, split seed and role (val, test; models fit on all training parts): coverage (units with a finite
        score) per class; ROC-AUC on covered units (attack vs benign, vs benign UDP, vs benign TCP, per attack kind);
        unit-level AUC with uncovered units at -inf; ties (share of covered units at the most frequent value and at
        the maximum); the recall reachable at all (attack coverage) against the C1 target r*_s; the C1 rule restricted
        to covered units (threshold from covered validation attack units at r*_s). Raw vs masked AUC on the units both
        cover. Score deciles per class (seed 42, val). -> score_diag.csv, raw_vs_masked.csv, deciles.csv
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

DEV_SIM = os.path.join(os.path.dirname(HERE), "results/2026-11-25_EXP15_nsb2p_dev/sim")
RFH = "RF-history_nolen"
PKT = ["LUCID_masked", "LUCID_raw", "SecCDAN_masked", "SecCDAN_raw", "iForest_masked", "iForest_raw", "Entropy",
       "Kitsune_masked", RFH, "card"]


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


# ------------------------------------------------------------------ inputs
def inputs(ids, out):
    import nsb2p_pcap as P, lucid_adapter as LA, iforest_zhang as IF, kitsune_adapter as KA, seccdan_adapter as SA
    rows, drops = [], []
    for sid in ids:
        cap, win = P.scenario_files(DEV_SIM, sid, "gateway")
        role = P.roles(win)[0]
        att = np.array(sorted(a for a, r in role.items() if r == "attacker"), np.uint32)
        diff = {}
        n = 0
        for r in P.read(cap):
            nf = r[r["frag_off"] != 0]
            a = np.isin(nf["src"], att)
            drops.append({"scenario_id": sid, "nonfirst_frag_from_attacker": int(a.sum()), "nonfirst_frag_from_benign": int((~a).sum()),
                          "nonfirst_frag_proto": ",".join(map(str, np.unique(nf["proto"])))})
            r = r[r["frag_off"] == 0]; n += len(r)
            for name, f, cols in [
                    ("LUCID", lambda r, m: LA._features(r, "raw:", m)[0],
                     ["ts", "ip_len", "highest_layer", "ip_flags", "protocols", "tcp_len", "tcp_ack", "tcp_flags", "tcp_win", "udp_len", "icmp_type"]),
                    ("iForest", lambda r, m: IF._pkt_features(r, m)[0],
                     ["ip_len", "payload_len", "header_len", "iat", "direction", "tcp_flags", "tcp_win", "ttl"]),
                    ("Kitsune", lambda r, m: np.array([l.split("\t") for l in KA._lines(r, "gateway", m)[0]], dtype=object),
                     KA.FIELDS if hasattr(KA, "FIELDS") else None)]:
                xr, xm = f(r, False), f(r, True)
                cols = cols or [f"field{i}" for i in range(xr.shape[1])]
                for j, c in enumerate(cols):
                    d = diff.setdefault((name, c), [0, 0])
                    d[0] += int((xr[:, j] != xm[:, j]).sum()); d[1] += len(xr)
        for (name, c), (k, t) in diff.items():
            rows.append({"scenario_id": sid, "adapter": name, "column": c, "packets": t, "differ": k, "share": k / max(t, 1)})
        br = SA.extract_scenario_fast(DEV_SIM, sid, masked=False); bm = SA.extract_scenario_fast(DEV_SIM, sid, masked=True)
        common = br.index.intersection(bm.index)
        for c in ["PL", "IAT", "DIR", "WIN", "FLG", "TTL", "LABEL-bin", "N_PKTS"]:
            k = sum(not np.array_equal(np.asarray(x), np.asarray(z)) for x, z in zip(br.loc[common, c], bm.loc[common, c]))
            rows.append({"scenario_id": sid, "adapter": "SecCDAN", "column": c, "packets": len(common), "differ": int(k),
                         "share": k / max(len(common), 1), "note": f"biflows raw {len(br)}, masked {len(bm)}, common {len(common)}"})
    pd.DataFrame(rows).to_csv(os.path.join(out, "inputs.csv"), index=False)
    D = pd.DataFrame(drops).groupby("scenario_id").agg({"nonfirst_frag_from_attacker": "sum", "nonfirst_frag_from_benign": "sum",
                                                         "nonfirst_frag_proto": lambda s: ",".join(sorted(set(",".join(s).split(",")) - {""}))})
    D.to_csv(os.path.join(out, "dropped.csv"))
    R = pd.DataFrame(rows)
    print(R.groupby(["adapter", "column"])[["differ", "packets"]].sum().assign(share=lambda d: d.differ / d.packets).round(4).to_string())
    print(D.to_string())


# ------------------------------------------------------------------ scores
def scores(dirs, out):
    U = E.load_units()
    F = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "scores", "*__all__*.npz")):
            m, s, role = re.match(r"(.+)__all__s(\d+)__(\w+)\.npz", os.path.basename(f)).groups()
            if m in PKT: F[(m, int(s), role)] = f
    load = lambda k: (lambda z: pd.Series(z["score"].astype(float), index=z["idx"]))(np.load(F[k]))
    rows, rvm, dec = [], [], []
    for seed in N.SEEDS:
        uv = E.role_units(U, seed, "val")
        r = N.rates(load((RFH, seed, "val")).reindex(uv.index).to_numpy(), uv.y.to_numpy(), uv.cls.to_numpy(), np.nextafter(0.5, 1))["recall"]
        for role in ("val", "test"):
            ue = E.role_units(U, seed, role)
            cache = {}
            for m in PKT:
                if (m, seed, role) not in F: continue
                s = load((m, seed, role)); u = ue.loc[s.index]; cache[m] = s
                cov = np.isfinite(s.to_numpy()); y = u.y.to_numpy(); cls = u.cls.to_numpy(); x = s.to_numpy()
                c = u[cov]; sc = x[cov]; yc = y[cov]
                vals, cnt = np.unique(sc, return_counts=True)
                row = {"seed": seed, "role": role, "method": m, "units": len(u), "r_star": r,
                       "cov_attack": cov[y == 1].mean(), "cov_benign_udp": cov[cls == "benign_udp"].mean(),
                       "cov_benign_tcp": cov[cls == "benign_tcp"].mean(), "nonfinite_pos": int(np.isposinf(x).sum() + np.isnan(x).sum()),
                       "auc_cov": auc(yc, sc), "auc_cov_vs_udp": auc(yc[c.cls != "benign_tcp"], sc[(c.cls != "benign_tcp").to_numpy()]),
                       "auc_cov_vs_tcp": auc(yc[c.cls != "benign_udp"], sc[(c.cls != "benign_udp").to_numpy()]),
                       "auc_unit": auc(y, np.where(cov, x, np.nanmin(sc) - 1 if len(sc) else 0)),
                       "n_unique": len(vals), "share_mode": cnt.max() / len(sc) if len(sc) else np.nan,
                       "share_at_max": (sc == sc.max()).mean() if len(sc) else np.nan}
                for k, g in c[c.y == 1].groupby(c.part + "_" + c.attackKind):
                    mk = (c.y == 0) | (c.index.isin(g.index))
                    row[f"auc_cov_{k}"] = auc(c[mk].y.to_numpy(), sc[mk.to_numpy()])
                if role == "test":       # C1 rule on covered units only: threshold from covered val attack units
                    sv = load((m, seed, "val")); vv = uv.loc[sv.index]; okv = np.isfinite(sv.to_numpy())
                    t = N.thr_recall(sv.to_numpy()[okv], vv.y.to_numpy()[okv], r)
                    q = N.rates(sc, yc, c.cls.to_numpy(), t)
                    row.update({"c1cov_thr": t, "c1cov_fpr_udp": q["fpr_udp"], "c1cov_fpr_tcp": q["fpr_tcp"], "c1cov_recall": q["recall"]})
                rows.append(row)
                if seed == 42 and role == "val":
                    for k, g in c.groupby("cls"):
                        v = sc[(c.cls == k).to_numpy()]
                        dec.append({"method": m, "cls": k, "n": len(v), **{f"q{p}": np.quantile(v, p / 100) for p in (0, 10, 25, 50, 75, 90, 99, 100)}})
            for b in ("LUCID", "SecCDAN", "iForest"):
                if f"{b}_raw" in cache and f"{b}_masked" in cache:
                    a, z = cache[f"{b}_raw"], cache[f"{b}_masked"]
                    i = a.index[np.isfinite(a.to_numpy())].intersection(z.index[np.isfinite(z.to_numpy())])
                    u = ue.loc[i]
                    rvm.append({"seed": seed, "role": role, "base": b, "units_both": len(i), "auc_raw": auc(u.y.to_numpy(), a.loc[i].to_numpy()),
                                "auc_masked": auc(u.y.to_numpy(), z.loc[i].to_numpy()),
                                "spearman": float(pd.Series(a.loc[i].to_numpy()).corr(pd.Series(z.loc[i].to_numpy()), method="spearman"))})
            print(seed, role, "done", flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(out, "score_diag.csv"), index=False)
    pd.DataFrame(rvm).to_csv(os.path.join(out, "raw_vs_masked.csv"), index=False)
    pd.DataFrame(dec).to_csv(os.path.join(out, "deciles.csv"), index=False)
    num = [c for c in D.columns if c not in ("seed", "role", "method")]
    S = D.groupby(["role", "method"])[num].agg(["mean", "std"]); S.to_csv(os.path.join(out, "score_diag_summary.csv"))
    pd.set_option("display.width", 250)
    keep = ["cov_attack", "cov_benign_udp", "auc_cov", "auc_cov_vs_udp", "auc_unit", "share_mode", "c1cov_fpr_udp", "c1cov_recall"]
    print(D.groupby(["role", "method"])[[k for k in keep if k in D]].mean().round(4).to_string())
    print(pd.DataFrame(rvm).groupby(["role", "base"]).mean(numeric_only=True).round(4).to_string())


def kitsune_pair(d, out):
    """Official Kitsune (max AE 10) run on the raw and on the masked TSV of the same scenarios (files <id>_gateway[
    _masked].tsv/.json/.npz in d). Per packet toward the server after the grace period (t >= 2.0 s): packet-level
    ROC-AUC of the RMSE for attacker vs benign sources, and the share of RMSE values > 1e6 (normaliser blow-up)."""
    import nsb2p_pcap as P
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*_gateway.tsv"))):
        sid = os.path.basename(f)[:-len("_gateway.tsv")]
        role = P.roles(P.scenario_files(DEV_SIM, sid, "gateway")[1])[0]
        att = {P.ip_str(a) for a, r in role.items() if r == "attacker"}
        for v in ("", "_masked"):
            t = pd.read_csv(os.path.join(d, f"{sid}_gateway{v}.tsv"), sep="\t", usecols=["frame.time_epoch", "ip.src", "ip.dst"], dtype=str)
            rm = np.load(os.path.join(d, f"{sid}_gateway{v}.npz"))["rmse"]
            assert len(rm) == len(t), (len(rm), len(t))
            ts = t["frame.time_epoch"].astype(float).to_numpy()
            m = (t["ip.dst"] == N.SERVER).to_numpy() & (ts >= 2.0)
            y = t["ip.src"].isin(att).to_numpy()[m].astype(int); s = rm[m]
            rows.append({"scenario_id": sid, "input": "masked" if v else "raw", "packets": int(m.sum()), "attack_packets": int(y.sum()),
                         "auc_packet": auc(y, s), "share_rmse_gt_1e6": float((s > 1e6).mean()),
                         "share_rmse_gt_1e6_benign": float((s[y == 0] > 1e6).mean()), "median_attack": float(np.median(s[y == 1])),
                         "median_benign": float(np.median(s[y == 0]))})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "kitsune_pair.csv"), index=False); print(R.round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--scores", nargs="*", default=[]); ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--kitsune-pair", default="", help="folder with raw and masked Kitsune runs of the same scenarios")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.ids: inputs(a.ids, a.out)
    if a.scores: scores(a.scores, a.out)
    if a.kitsune_pair: kitsune_pair(a.kitsune_pair, a.out)


if __name__ == "__main__":
    main()
