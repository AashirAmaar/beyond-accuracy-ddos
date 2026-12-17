#!/usr/bin/env python3
"""Build every Paper B table from a run's results and compare it with the manuscript (main_revised.tex).

    python3 analysis/tables.py results/<run>

Reads audit.json, grid.csv, grid_windows.csv, holdout.csv, transfer.csv, shap_s4.csv (whichever exist) and
writes VALIDATION.md (paper value | rebuilt value | difference, per table) and tables.csv (long format).
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

MODELS = ["RF", "XGBoost", "LightGBM", "CatBoost", "LogReg"]
TREES = MODELS[:4]
ATTACK_START, N_FLOWS_MAX = 3.633, 3008

# ---- values printed in the manuscript ------------------------------------------------------------------
PAPER = {
    "settings": {  # F1, config split, mean of five seeds
        ("original", "RF"): [1.0000, 0.9998, 0.9997, 0.9979], ("original", "XGBoost"): [1.0000, 0.9999, 0.9995, 0.9977],
        ("original", "LightGBM"): [0.9999, 0.9999, 0.9996, 0.9983], ("original", "CatBoost"): [1.0000, 0.9999, 0.9994, 0.9984],
        ("original", "LogReg"): [0.9979, 0.9946, 0.9929, 0.9875],
        ("balanced", "RF"): [1.0000, 0.9991, 0.9979, 0.9953], ("balanced", "XGBoost"): [1.0000, 0.9991, 0.9973, 0.9939],
        ("balanced", "LightGBM"): [0.9999, 0.9994, 0.9971, 0.9941], ("balanced", "CatBoost"): [1.0000, 0.9987, 0.9968, 0.9920],
        ("balanced", "LogReg"): [0.9743, 0.9540, 0.9175, 0.9179]},
    "audit": {"benign_udp_distinct_tx": 4, "lookup_f1_all_udp": 1.000, "lookup_f1_heldout_configs": 1.000,
              "attack_tx0_share": 0.250, "attack_tx0_postattack_short_share": 1.00, "columns_identical_to_label": "attack_flag"},
    "rq1": {  # S4 F1 mean, SD: (balanced row, balanced config, original row, original config)
        "RF": [(.9988, .0004), (.9953, .0025), (.9999, .0000), (.9979, .0015)],
        "XGBoost": [(.9975, .0003), (.9939, .0033), (.9998, .0000), (.9977, .0016)],
        "LightGBM": [(.9976, .0005), (.9941, .0026), (.9998, .0000), (.9983, .0011)],
        "CatBoost": [(.9961, .0005), (.9920, .0028), (.9993, .0001), (.9984, .0009)],
        "LogReg": [(.9269, .0007), (.9179, .0292), (.9885, .0001), (.9875, .0027)]},
    "friedman_max_p": 0.004,
    "shap": {"packet_loss_rate": 5.232, "jitter_seconds": 1.664, "tx_bytes_window": 0.931, "delay_seconds": 0.755,
             "rx_bytes_window": 0.609, "lost_packets_window": 0.423, "throughput_mbps": 0.000},
    "transfer": {"Random Forest": [0.9844, 0.9686, 1.0000, 0.9390], "XGBoost": [0.9843, 0.9682, 1.0000, 0.9383],
                 "LightGBM": [0.9843, 0.9683, 1.0000, 0.9386], "CatBoost": [0.9812, 0.9617, 1.0000, 0.9263]},
    "rq3": [  # (label, kind, factor, test level, attack recall, benign recall); XGBoost S4
        ("Other attack types -> each type (min)", "leave_one_out", "attack_type", None, 0.995, 0.987),
        ("Other attack types -> each type (max)", "leave_one_out", "attack_type", None, 0.998, 0.991),
        ("N_udp >= 1000 -> 100", "high_to_low", "n_attackers", "100", 0.515, 1.000),
        ("N_udp >= 1000 -> 300", "high_to_low", "n_attackers", "300", 0.964, 0.996),
        ("N_udp <= 300 -> 3000", "low_to_high", "n_attackers", "3000", 0.906, 0.880),
        ("R >= 1 Mbps -> 500 Kbps", "high_to_low", "attack_rate", "500Kbps", 0.918, 0.992),
        ("s_pkt >= 512 -> 64", "high_to_low", "packet_size", "64", 0.868, 0.996),
        ("Long -> short attacks", "high_to_low", "attack_duration", "short", 0.499, 0.996),
        ("N_tcp = 5 -> 20", "low_to_high", "n_tcp", "20", 0.999, 0.875)],
    "rq3_lightgbm_ntcp_benign": 0.822,
    "envelope": {100: [0.523, 0.995, 0.922], 300: [0.996, 1.000, 1.000], 1000: [1.000, 1.000, 1.000],
                 2000: [1.000, 1.000, 1.000], 3000: [1.000, 1.000, 0.999]},
    "rq4": {  # original S4: F1, BA, FPR TCP %, FPR UDP %, A_h
        "RF": [0.9979, 0.9963, 0.37, 0.00, 12.0], "XGBoost": [0.9977, 0.9936, 0.96, 0.00, 30.9],
        "LightGBM": [0.9983, 0.9943, 0.93, 0.00, 29.9], "CatBoost": [0.9984, 0.9852, 3.06, 0.10, 98.7],
        "LogReg": [0.9875, 0.7319, 51.5, 65.8, 1909]},
    "rq5": {"attack": [0.996, 0.996, 0.995, 0.993, 0.993, 0.991], "benign": [1.000, 0.999, 0.981, 0.990, 0.980, 0.977],
            "time_to_detect_s": 0.37},
    "netperf": {"Normal": [0.7955, 0.0058, 38.4231, 1.1942], "N=100": [0.0, 0.1733, 153.6905, 8.4303],
                "N=300": [0.0, 0.4002, 153.4244, 21.0969], "N=1000": [0.0, 0.5949, 95.1037, 33.5876],
                "N=2000": [0.0, 0.6624, 77.8082, 34.5721], "N=3000": [0.0, 0.6927, 70.9613, 32.2417]},
    "timing": {  # latency ms, throughput samples/s, window ms, margin %; balanced dataset
        ("RF", "S1"): [0.4589, 2179, 1380.5, -38.1], ("RF", "S4"): [0.5500, 1818, 1654.4, -65.4],
        ("XGBoost", "S1"): [0.0268, 37313, 80.6, 91.9], ("XGBoost", "S4"): [0.0251, 39841, 75.5, 92.5],
        ("LightGBM", "S1"): [0.0262, 38168, 78.8, 92.1], ("LightGBM", "S4"): [0.0239, 41841, 71.9, 92.8],
        ("CatBoost", "S1"): [0.0591, 16920, 177.8, 82.2], ("CatBoost", "S4"): [0.0574, 17422, 172.6, 82.7]},
}

out_rows, md = [], []


def emit(table, item, paper, rebuilt, fmt="{:.4f}"):
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (fmt.format(v) if isinstance(v, (int, float, np.floating)) else str(v))
    diff = (rebuilt - paper) if isinstance(paper, (int, float)) and isinstance(rebuilt, (int, float, np.floating)) else None
    out_rows.append({"table": table, "item": item, "paper": paper, "rebuilt": rebuilt, "diff": diff})
    md.append(f"| {item} | {f(paper)} | {f(rebuilt)} | {'' if diff is None else f'{diff:+.4f}'} |")


def section(title, note=""):
    md.extend(["", f"## {title}", note, "", "| Item | Paper | Rebuilt | Diff |", "|---|---|---|---|"])


def main():
    run = sys.argv[1]
    p = lambda name: os.path.join(run, name)
    md.extend([f"# Paper B validation: `{run}`", "",
               "Rebuilt value vs the value printed in `manuscript/main_revised.tex`. Model-based results use a 20% sample "
               "of whole scenarios (seed 42) and split seeds 42/123/456/789/1024, so they are not expected to match to "
               "the last digit; the audit uses all records and should match exactly."])

    if os.path.exists(p("audit/audit.json")) or os.path.exists(p("audit.json")):
        a = json.load(open(p("audit/audit.json") if os.path.exists(p("audit/audit.json")) else p("audit.json")))
        section("Shortcut Audit (all 5,270,508 records)")
        P = PAPER["audit"]
        emit("audit", "Distinct b_tx in benign UDP windows", P["benign_udp_distinct_tx"], a["benign_udp_distinct_tx"], "{}")
        emit("audit", "Lookup-rule F1, all UDP records", P["lookup_f1_all_udp"], a["lookup_f1_all_udp"], "{:.3f}")
        emit("audit", "Lookup-rule F1, held-out configs (min over seeds)", P["lookup_f1_heldout_configs"],
             min(a["lookup_f1_heldout_configs_per_seed"]), "{:.3f}")
        emit("audit", "Attack-labelled windows with b_tx = 0", P["attack_tx0_share"], a["attack_tx0_share"], "{:.3f}")
        emit("audit", "  of which post-attack windows of short attacks", P["attack_tx0_postattack_short_share"],
             a["attack_tx0_postattack_short_share"], "{:.3f}")
        emit("audit", "Columns identical to the label", P["columns_identical_to_label"], ",".join(a["columns_identical_to_label"]), "{}")

    if os.path.exists(p("grid/grid.csv")):
        g = pd.read_csv(p("grid/grid.csv"))
        agg = g.groupby(["version", "protocol", "setting", "model"]).agg(
            f1=("f1", "mean"), f1_sd=("f1", "std"), ba=("ba", "mean"), fpr_tcp=("fpr_tcp", "mean"),
            fpr_udp=("fpr_udp", "mean"), ah=("alarms_per_hour", "mean"), n=("f1", "size"))
        g["lat_ms"] = g["predict_s"] / g["n_test"] * 1000
        lat = g.groupby(["version", "protocol", "setting", "model"])["lat_ms"].mean()

        section("Conventional evaluation: F1 by feature setting (config split, mean of 5 seeds)")
        for (ver, model), vals in PAPER["settings"].items():
            for s, pv in zip(["S1", "S2", "S3", "S4"], vals):
                emit("settings", f"{ver[:4]}. {model} {s}", pv, agg.loc[(ver, "config", s, model), "f1"])

        section("RQ1: F1 mean ± SD by split protocol, S4",
                "Scenario-level split (paper: 'falls in between') is listed after each model.")
        for model, vals in PAPER["rq1"].items():
            for (ver, proto), (pm, psd) in zip([("balanced", "row"), ("balanced", "config"), ("original", "row"),
                                                ("original", "config")], vals):
                r = agg.loc[(ver, proto, "S4", model)]
                emit("rq1", f"{model} {ver[:4]}. {proto} mean", pm, r["f1"])
                emit("rq1", f"{model} {ver[:4]}. {proto} SD", psd, r["f1_sd"])
            for ver in ("balanced", "original"):
                emit("rq1", f"{model} {ver[:4]}. scenario mean (between row and config)", None,
                     agg.loc[(ver, "scenario", "S4", model), "f1"])
        section("RQ1: row-level inflation, S4 (paper text: 'raise F1 by 0.002--0.004'; "
                "'larger than the spread between the four tree-based models')",
                "Paper column = the same difference computed from the paper's own TABLE (F1 by split protocol).")
        for ver, (ri, ci) in (("balanced", (0, 1)), ("original", (2, 3))):
            for model in TREES:
                pv = PAPER["rq1"][model][ri][0] - PAPER["rq1"][model][ci][0]
                emit("rq1_inflation", f"{model} {ver[:4]}. dF1 row - config", round(pv, 4),
                     agg.loc[(ver, "row", "S4", model), "f1"] - agg.loc[(ver, "config", "S4", model), "f1"])
            pspread = [PAPER["rq1"][m][ci][0] for m in TREES]
            rspread = [agg.loc[(ver, "config", "S4", m), "f1"] for m in TREES]
            emit("rq1_inflation", f"{ver[:4]}. tree-model F1 spread (max - min), config", round(max(pspread) - min(pspread), 4),
                 max(rspread) - min(rspread))
        def friedman(d, index, models):
            piv = d.pivot_table(index=index, columns="model", values="f1")[models]
            return friedmanchisquare(*[piv[m] for m in models]).pvalue
        # Algorithm "Controlled Evaluation Framework": "Friedman test on model ranks per protocol and setting",
        # i.e. one test per (protocol, setting) with blocks = dataset version x split seed (10 blocks).
        section("RQ1: Friedman test on model ranks per protocol and setting (blocks = version x seed, 5 models)",
                "As specified in the manuscript's framework algorithm. Below: finer (per version, 5 blocks) and "
                "tree-models-only variants.")
        worst = 0
        for (proto, s), d in g.groupby(["protocol", "setting"]):
            pval = friedman(d, ["version", "seed"], MODELS)
            worst = max(worst, pval)
            emit("friedman", f"p, {proto} {s}", None, pval, "{:.2e}")
        emit("friedman", "max p, per protocol x setting (paper: <= 0.004)", PAPER["friedman_max_p"], worst, "{:.2e}")
        fine = {k: friedman(d, ["seed"], MODELS) for k, d in g.groupby(["version", "protocol", "setting"])}
        emit("friedman", f"max p, per version x protocol x setting (5 blocks); cells > 0.004: "
             f"{sum(v > 0.004 for v in fine.values())}/{len(fine)}", None, max(fine.values()), "{:.4f}")
        trees = {k: friedman(d, ["version", "seed"], TREES) for k, d in g.groupby(["protocol", "setting"])}
        emit("friedman", f"trees only, per protocol x setting: max p; cells with p < 0.05: "
             f"{sum(v < 0.05 for v in trees.values())}/{len(trees)}", None, max(trees.values()), "{:.4f}")
        md.append("")
        md.append("Tree-model ranking, config split, per dataset version (mean rank over the five seeds, 1 = best; "
                  "paper: 'Random Forest ranks first from S3 onwards while CatBoost falls from tied first under S1 "
                  "to fourth'):")
        md.append("")
        cfg = g[g.protocol == "config"]
        for (ver, s), d in cfg.groupby(["version", "setting"]):
            piv = d.pivot(index="seed", columns="model", values="f1")[TREES]
            r = piv.rank(axis=1, ascending=False).mean().sort_values()
            sd = piv.std().mean()
            md.append(f"- {ver} {s}: " + ", ".join(f"{m} {v:.1f}" for m, v in r.items())
                      + f" (mean F1 range {piv.mean().max() - piv.mean().min():.5f}; mean across-seed SD {sd:.5f})")

        section("RQ4: what attack-class F1 hides (original, S4, config split)")
        for model, (pf1, pba, ptcp, pudp, pah) in PAPER["rq4"].items():
            r = agg.loc[("original", "config", "S4", model)]
            emit("rq4", f"{model} F1", pf1, r["f1"]); emit("rq4", f"{model} BA", pba, r["ba"])
            emit("rq4", f"{model} FPR TCP %", ptcp, 100 * r["fpr_tcp"], "{:.2f}")
            emit("rq4", f"{model} FPR UDP %", pudp, 100 * r["fpr_udp"], "{:.2f}")
            emit("rq4", f"{model} A_h", pah, r["ah"], "{:.1f}")
        ah = lambda m: agg.loc[("original", "config", "S4", m), "ah"]
        emit("rq4", "CatBoost A_h / RF A_h (paper: 'eight times')", round(98.7 / 12.0, 2), ah("CatBoost") / ah("RF"), "{:.2f}")

        section("Inference budget (balanced, config split, mean over seeds; machine-dependent)",
                "Rebuilt latency = predict() time / test records (16 cores). The last item per model is fit() time / "
                "test records, the quantity the notebook's final model loops record as 'lat_ms' "
                "(analysis/colab_untitled12.py L10067-10069, L10269-10271); see analysis/notebook_timing.py.")
        g["fit_ms"] = g["fit_s"] / g["n_test"] * 1000
        fit_lat = g.groupby(["version", "protocol", "setting", "model"])["fit_ms"].mean()
        for (model, s), (plat, ptp, pwin, pmar) in PAPER["timing"].items():
            l = lat.loc[("balanced", "config", s, model)]
            emit("timing", f"{model} {s} latency ms", plat, l)
            emit("timing", f"{model} {s} fit() time / test record, ms (not inference)", None,
                 fit_lat.loc[("balanced", "config", s, model)])
            emit("timing", f"{model} {s} window ms", pwin, l * N_FLOWS_MAX, "{:.1f}")
            emit("timing", f"{model} {s} margin %", pmar, (1 - l * N_FLOWS_MAX / 1000) * 100, "{:.1f}")

    if os.path.exists(p("grid/grid_windows.csv")):
        w = pd.read_csv(p("grid/grid_windows.csv"))
        w = w[(w.version == "original") & (w.protocol == "config") & (w.setting == "S4") & (w.model == "XGBoost")]
        section("RQ5: per-window recall, XGBoost S4 (original, config split, 5 seeds pooled)")
        per = w.groupby(["w", "y"])[["flagged", "n"]].sum()
        for i, win in enumerate(range(3, 9)):
            emit("rq5", f"window {win} attack recall", PAPER["rq5"]["attack"][i], per.loc[(win, 1), "flagged"] / per.loc[(win, 1), "n"], "{:.3f}")
            b = per.loc[(win, 0)]
            emit("rq5", f"window {win} benign recall", PAPER["rq5"]["benign"][i], 1 - b["flagged"] / b["n"], "{:.3f}")
        att = w[(w.y == 1) & (w.flagged > 0)].groupby(["seed", "scenario_id"])["w"].min()
        n_attacked = w[w.y == 1].groupby("seed")["scenario_id"].nunique().sum()
        emit("rq5", "attacked test scenarios detected (seed x scenario; paper: every one)", None,
             f"{len(att)}/{n_attacked}", "{}")
        ttd = (att + 1 - ATTACK_START)
        emit("rq5", "time-to-detect s (max over attacked test scenarios)", PAPER["rq5"]["time_to_detect_s"], ttd.max(), "{:.3f}")
        emit("rq5", "time-to-detect s (min)", PAPER["rq5"]["time_to_detect_s"], ttd.min(), "{:.3f}")

    if os.path.exists(p("holdout/holdout.csv")):
        h = pd.read_csv(p("holdout/holdout.csv"), dtype={"test": str})
        x = h[h.model == "XGBoost"]
        section("RQ3: held-out factors, XGBoost S4 (attack recall / benign recall)")
        for label, kind, factor, level, pa, pb in PAPER["rq3"]:
            sel = x[(x.kind == kind) & (x.factor == factor)]
            if level is None:
                agg_fn = min if "(min)" in label else max
                ra, rb = agg_fn(sel["recall"]), agg_fn(sel["benign_recall"])
            else:
                r = sel[sel.test == level].iloc[0]; ra, rb = r["recall"], r["benign_recall"]
            emit("rq3", f"{label}: attack recall", pa, ra, "{:.3f}")
            emit("rq3", f"{label}: benign recall", pb, rb, "{:.3f}")
        lg = h[(h.model == "LightGBM") & (h.kind == "low_to_high") & (h.factor == "n_tcp") & (h.test == "20")]
        if len(lg):
            emit("rq3", "LightGBM N_tcp 5 -> 20: benign recall", PAPER["rq3_lightgbm_ntcp_benign"], lg.iloc[0]["benign_recall"], "{:.3f}")
        section("Operating envelope: XGBoost attack recall, each (N_udp, R_attack) cell held out")
        env = x[x.kind == "envelope"].set_index("test")["recall"]
        for n, vals in PAPER["envelope"].items():
            for r, pv in zip(["500Kbps", "1Mbps", "2Mbps"], vals):
                emit("envelope", f"N_udp {n}, {r}", pv, env.get(f"{n}|{r}", np.nan), "{:.3f}")

    if os.path.exists(p("transfer/transfer.csv")):
        t = pd.read_csv(p("transfer/transfer.csv")).set_index("model")
        section("Hard-scenario transfer (S3, trained on the balanced dataset)", "Ported from the Colab notebook.")
        for model, vals in PAPER["transfer"].items():
            for col, pv in zip(["accuracy", "f1_attack", "precision_attack", "recall_attack"], vals):
                emit("transfer", f"{model} {col}", pv, t.loc[model, col])

    if os.path.exists(p("shap/shap_s4.csv")):
        s = pd.read_csv(p("shap/shap_s4.csv")).set_index("feature")["mean_abs_shap"]
        section("SHAP, XGBoost S4 (mean |SHAP|)", "Ported from the Colab notebook (full data, scenario split, 2,000 rows).")
        for feat, pv in PAPER["shap"].items():
            emit("shap", f"{feat} (rank {list(s.index).index(feat) + 1})", pv, s[feat], "{:.3f}")

    if os.path.exists(p("figures/netperf.csv")):
        net = pd.read_csv(p("figures/netperf.csv"))
        pub = net[net.view == "as_published"].set_index("group")
        section("Network-performance figure (values hard-coded in the Colab plotting cell)",
                "'N=<n>' columns are attack-labelled records, i.e. the attacker flows themselves (UDP, so G_TCP = 0 "
                "by construction); see the next section for legitimate TCP flows under attack.")
        for grp, vals in PAPER["netperf"].items():
            for col, pv in zip(["G_TCP_mbps", "rho", "delay_ms", "jitter_ms"], vals):
                emit("netperf", f"{grp} {col}", pv, pub.loc[grp, col])
        lw = net[net.view == "legit_tcp_window"].set_index("group")
        if len(lw):
            section("Legitimate TCP flows under attack (not in the paper; what the figure's G_TCP panel should show)",
                    "Steady state before the attack (windows 1-2) vs the first fully attacked windows (4-5).")
            for grp in lw.index:
                emit("netperf_legit", f"{grp} G_TCP_mbps", None, lw.loc[grp, "G_TCP_mbps"])
                emit("netperf_legit", f"{grp} rho", None, lw.loc[grp, "rho"])
    if os.path.exists(p("figures/correlation.csv")):
        c = pd.read_csv(p("figures/correlation.csv"))
        section("Feature-correlation figure")
        emit("correlation", "max |r| over numeric behaviour features (paper: < 0.34)", 0.34, c["abs_r"].max())

    pd.DataFrame(out_rows).to_csv(p("tables.csv"), index=False)
    open(p("VALIDATION.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
