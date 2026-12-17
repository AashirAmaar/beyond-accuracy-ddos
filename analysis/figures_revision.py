#!/usr/bin/env python3
"""Revision figures (tracker C21, C17, A2, T5; author 2026-11-20). Reads gated runs only (docs/runs.md); computes
nothing new beyond means and SDs over seeds of numbers already in those runs.

    python3 analysis/figures_revision.py --out results/<run>

Each figure is written as <name>.pdf and <name>.png (descriptive names, T5) with <name>.csv holding the plotted values.
Colors: the dataviz reference palette (categorical slots in fixed order; light mode, print), thin marks, one y-axis.
  fig_benign_tcp_throughput_by_direction   A2, C05, C09  EXP04 tcp_by_window.csv: benign TCP only, forward vs ACK flows (r8: one column, no title)
  fig_feature_profiles_by_class            C17           EXP05 profile_by_window.csv: median per window and class
  fig_v2_label_variants_ba                 R3, C06, C21  EXP09a (+ no-byte settings): BA original vs activity-aware
  fig_v2_transformer_vs_rf                 N4            EXP12 v2: BA per model, original vs activity-aware
  fig_uda_target_f1_by_epoch               C19, C16      EXP11: target F1 per adaptation epoch, mean +- SD over seeds
  fig_inference_latency_per_window         C20, C03, A1  EXP02 latency.csv: median ms per 1-s window vs flows
  fig_topology_v2                          C01           TikZ source figures/tikz/fig_topology_v2.tex (Fig. 1)
  fig_feature_correlation                  C06, T5       review_2026-11-09 correlation.csv, manuscript symbols (r6)
r6 (2026-11-23): profile panels titled with the manuscript symbols (theta_TCP, cumulative columns marked); Fig. 1 units
Mbps/Kbps and a wider frame; the correlation figure redrawn.
r7 (2026-12-09, author; writing tracker P9): label-variant, Transformer and latency figures without in-image titles (the
caption carries them), drawn at their print width (full width 7.16 in, one column 3.5 in) so fonts are not scaled down;
the Transformer figure redrawn for one column; the latency figure keeps direct line labels and drops the legend.
r9 (2026-12-14, author; writing tracker P18): one colour per method in every figure (METHOD_COLOR: CARD, RF-history and
the Transformer take the first three reference slots, which pass the dataviz validator on all pairs, light mode; DANN and
CDAN, drawn only in the adaptation figure, take violet and magenta; every other method is neutral ink and is named on the
axis or by a direct label), so the label-variant, Transformer, adaptation and latency figures are redrawn without the
slot-by-index colours. Three new one-column figures, means and SDs over seeds of gated runs only:
  fig_v2_benign_alarms_by_class            P18           EXP09a no-byte active grid.csv + EXP12 S4wnb active results.csv:
                                                         FPR on benign UDP and benign TCP records, with and without history
  fig_card_sealed_alarms_recall            P18           EXP19r main_table.csv: A_h on benign UDP at C1, recall at C2
  fig_card_cic_p1_p2                       P18           EXP18 r2 per_seed.csv: benign FPR at P1, recall at P2
Fig. 1 is redrawn for one column (TikZ), without its in-image title and frame.
r11 (2026-12-14, author; writing tracker P19): every matplotlib figure redrawn in the style of the 2026-12-09 draft's
Figs. 5, 7 and 8 (r7): blue circles and orange squares (or blue and orange lines) for the two variants of a pair, mean
+- SD error bars or bands over seeds, small multiples with short panel titles, light grid, legend on top, axis labels
with units, no in-image title, drawn at print width (one column <= 3.5 in, full width <= 7.16 in) so fonts are not
scaled. Colour rule (replaces r9's METHOD_COLOR): blue / orange mark the first / second variant of the pair a figure
compares (original / activity-aware labels; per record / with flow history; DANN / CDAN, the only methods drawn in
colour, and only in the adaptation figure); figures without a pair draw one blue series, and methods are named on the
axis or in the legend. Colour marks the variant, not the method: a method in a pair figure takes the variant's colour
(RF-history and the Transformer are orange in the benign-alarm figure, blue in the sealed-run figure, both in the
Transformer figure). Data unchanged: every
.csv equals its source run's (r7, r8, r9, r10, r6).
r12 (2026-12-14, author; writing tracker P19): label-variant figure 1.85 in high (was 2.25), one shared x-axis label,
y grid every 0.1; same data and fonts.
r13 (2026-12-16, author; writing tracker P20): two new one-column figures and three redrawn, data of gated runs only:
  fig_operating_envelope                   P20           review_2026-11-09 tables.csv "envelope" rows (rebuilt column):
                                                         XGBoost attack recall per held-out (N_udp, R_attack) cell, heatmap
  fig_card_criteria                        P20           EXP19r criteria_final.json (3 x 2 panels): C1-C5 of CARD (and RF-history
                                                         where the criterion compares them) against the pass bound; the
                                                         bounds of C1-C3 follow CRITERIA.md C and B.3 (more than one seed
                                                         SD = the difference exceeds the larger SD) and are written to the CSV
  fig_v2_transformer_vs_rf                 redrawn compact (horizontal rows, one column, 1.6 in), same data
  fig_benign_tcp_throughput_by_direction   one marker per attacker count (greyscale), same data
  fig_uda_target_f1_by_epoch               DANN circle / CDAN square markers (greyscale), same data
  fig_v2_benign_alarms_by_class / fig_benign_tcp_throughput_by_direction  2.3 / 2.1 in high (page budget), same data
  fig_operating_envelope 1.2 in, fig_card_criteria 3 x 2 panels 1.95 in (page budget)
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
RUNS = {
    "exp04": "2026-11-19_EXP04_legit_tcp", "exp05": "2026-11-16_EXP05_feature_profiles",
    "exp02": "2026-11-19_EXP02_inference_cost",
    "exp09a": "2026-11-19_EXP09a_framework_v2", "exp09a_active": "2026-11-19_EXP09a_framework_v2_active",
    "nb": "2026-11-20_EXP09a_v2_nobytes", "nb_active": "2026-11-20_EXP09a_v2_nobytes_active",
    "exp12": "{d}_EXP12_transformer_v2_{f}", "exp12_active": "2026-11-20_EXP12_transformer_v2_{f}_active",
    "uda": "2026-11-19_EXP11_uda_{p}", "uda_active": "2026-11-20_EXP11_uda_{p}_active",
    "review": "review_2026-11-09",
    "exp19r": "2026-12-05_EXP19r_report", "exp18": "2026-12-12_EXP18_cic_r2",
}
# Manuscript symbols for the released columns (writing repo canon, 2026-11-23: tcp_goodput_mbps is the TCP receive
# throughput theta_TCP, not goodput; loss has a cumulative denominator and delay/jitter are cumulative, G3).
SYMBOL = {"tx_bytes_window": r"$b_{tx}$ (bytes)", "rx_bytes_window": r"$b_{rx}$ (bytes)",
          "throughput_mbps": r"$\theta$ (Mbps)", "lost_packets_window": r"$p_{lost}$ (packets)",
          "tcp_goodput_mbps": r"$\theta_{TCP}$ (Mbps)", "packet_loss_rate": r"$\rho$ (cum. denominator)",
          "delay_seconds": r"$\delta$ (s, cumulative)", "jitter_seconds": r"$J$ (s, cumulative)"}
PAIRS = [("original_to_hard_udp", "released → hard_udp"), ("original_to_v2udp", "released → v2 UDP"),
         ("v2udp_to_v2syn", "v2 UDP → v2 SYN"), ("v2lowN_to_v2N1000", "v2 N ≤ 300 → N = 1000")]
# dataviz reference palette, light mode (references/palette.md): categorical slots in fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]     # sequential (ordinal: N_udp levels)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# r11: the 2026-12-09 draft's pair encoding (r7): reference palette slots 1-2 (blue, orange), circle / square.
BLUE, ORANGE = SERIES[0], SERIES[1]
PAIR = [dict(fmt="o", color=BLUE), dict(fmt="s", color=ORANGE)]   # first / second variant of a pair
METHOD_COLOR = {"DANN": BLUE, "CDAN": ORANGE}   # the only methods drawn in colour (adaptation figure, as in r7)
MODELS = ["RF", "XGBoost", "LightGBM", "CatBoost", "LogReg"]
FEATS12 = ("S4", "S4w", "S4wnb")
COLW, FULLW = 3.5, 7.16   # IEEEtran column and text width, inches (r7)
TIKZ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "tikz")


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, out, name, data):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight")
    data.to_csv(os.path.join(out, name + ".csv"), index=False)
    plt.close(fig)
    print("wrote", name, flush=True)


def run(key, **kw):
    return os.path.join(R, RUNS[key].format(**kw))


def legend_top(fig, handles, labels, ncol, **kw):
    """r11: legend on top, centred above the panels (as r7's Fig. 8)."""
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol, handletextpad=0.3, columnspacing=1.0,
               handlelength=1.4, **kw)


def fig_tcp(out):
    t = pd.read_csv(os.path.join(run("exp04"), "tcp_by_window.csv"))
    t = t[(t.n_tcp == 5) & t.cls.isin(["benign_tcp_fwd", "benign_tcp_rev"])]   # n_tcp = 5 has every N_udp level (A8)
    # r8 (writing tracker P15): one column at print width, no in-image title (the caption carries it); r11: legend on top
    fig, axes = plt.subplots(1, 2, figsize=(COLW - 0.2, 2.1), sharey=True, layout="constrained")
    for ax, (cls, title) in zip(axes, [("benign_tcp_fwd", "Forward flows"), ("benign_tcp_rev", "ACK flows")]):
        ax.axvspan(2.5, 8.5, color="#f1f0ed", zorder=0, lw=0)
        for i, n in enumerate(sorted(t.n_attackers.unique())):
            d = t[(t.cls == cls) & (t.n_attackers == n)].sort_values("window_start")
            ax.plot(d.window_start, d.throughput_mean, marker="osD^v"[i], ms=3, lw=1.2, color=BLUE_RAMP[i],
                    label=f"{n:,}")   # r13: one marker per level, readable in greyscale
        ax.set_yscale("log"); ax.set_title(title, loc="left"); ax.set_xlabel("Window start (s)")
        ax.set_xticks(range(0, 9, 2))
        ax.text(8.4, 0.04, "attack", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7, ha="right")
    axes[0].set_ylabel("Mean throughput (Mbps)")
    h, l = axes[0].get_legend_handles_labels()
    legend_top(fig, h, l, 5, title="UDP attackers", title_fontsize=7)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.03)
    save(fig, out, "fig_benign_tcp_throughput_by_direction",
         t[["cls", "n_attackers", "window_start", "n", "throughput_mean", "throughput_q50"]])


def fig_profiles(out):
    p = pd.read_csv(os.path.join(run("exp05"), "profile_by_window.csv"))
    p = p[p.domain == "original"]
    feats = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window",
             "tcp_goodput_mbps", "packet_loss_rate", "delay_seconds", "jitter_seconds"]
    names = {"attack": "Attack UDP", "benign_tcp_fwd": "Benign TCP forward", "benign_tcp_rev": "Benign TCP ACK",
             "benign_udp": "Benign UDP"}
    marks = dict(zip(names, ["o", "s", "^", "D"]))
    fig, axes = plt.subplots(2, 4, figsize=(FULLW - 0.2, 3.7), layout="constrained")
    for ax, f in zip(axes.ravel(), feats):
        for i, (c, lab) in enumerate(names.items()):
            d = p[(p.feature == f) & (p.cls == c) & (p.n_present > 0)].sort_values("window_start")
            ax.plot(d.window_start, d.q50, marker=marks[c], ms=3, lw=1.2, color=SERIES[i], label=lab)
        ax.set_title(SYMBOL[f], loc="left"); ax.set_xticks(range(0, 9, 2))
        if f in ("tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window", "tcp_goodput_mbps"):
            ax.set_yscale("symlog", linthresh=1e-3 if f in ("throughput_mbps", "tcp_goodput_mbps") else 1)
            ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("Window start (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Median per window")
    h, l = axes[0, 0].get_legend_handles_labels()
    legend_top(fig, h, l, 4)
    save(fig, out, "fig_feature_profiles_by_class", p[p.feature.isin(feats)])


def ms(x):
    return pd.Series({"mean": x.mean(), "sd": x.std()})


def fig_label_variants(out):
    rows = []
    for key, lab in (("exp09a", "original"), ("exp09a_active", "activity-aware"), ("nb", "original"),
                     ("nb_active", "activity-aware")):
        g = pd.read_csv(os.path.join(run(key), "grid.csv"))
        g = g[(g.pooling == "pooled") & (g["eval"] == "all") & (g.protocol == "config")]
        s = g.groupby(["setting", "model"]).ba.apply(ms).unstack().reset_index()
        s["labels"] = lab
        rows.append(s)
    d = pd.concat(rows, ignore_index=True)
    settings = ["S1", "S2", "S3", "S4", "S3w", "S4w", "S4nb", "S4wnb"]
    tick = {"S1": r"$S_1$", "S2": r"$S_2$", "S3": r"$S_3$", "S4": r"$S_4$", "S3w": r"$S_{3w}$", "S4w": r"$S_{4w}$",
            "S4nb": r"$S_{4nb}$", "S4wnb": r"$S_{4wnb}$"}
    # r12 (author 2026-12-14, P19): lower height (2.25 -> 1.85 in), one shared x-axis label, same fonts
    fig, axes = plt.subplots(1, 5, figsize=(FULLW - 0.2, 1.85), sharey=True, layout="constrained")
    x = np.arange(len(settings))
    for ax, m in zip(axes, MODELS):
        for j, lab in enumerate(("original", "activity-aware")):
            e = d[(d.model == m) & (d.labels == lab)].set_index("setting").reindex(settings)
            ax.errorbar(x + (j - 0.5) * 0.28, e["mean"], yerr=e["sd"], ms=3.8, lw=1, capsize=0,
                        label=f"{lab} labels", **PAIR[j])
        ax.axvline(5.5, color=INK2, lw=0.6, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([tick[k] for k in settings], rotation=90); ax.set_title(m, loc="left")
    fig.supxlabel("Feature setting", fontsize=8)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_ylim(0.45, 1.01); axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])   # r12: grid every 0.1
    h, l = axes[0].get_legend_handles_labels()
    legend_top(fig, h, l, 2)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.02)
    save(fig, out, "fig_v2_label_variants_ba", d)


def fig_transformer(out):
    rows = []
    for f in FEATS12:
        for key, lab in (("exp12", "original"), ("exp12_active", "activity-aware")):
            d12 = "2026-11-20" if f == "S4wnb" else "2026-11-19"   # original-label S4wnb ran on 2026-11-20
            r = pd.read_csv(os.path.join(run(key, f=f, d=d12), "results.csv"))
            r = r[r.unit == "record"]
            s = r.groupby("model").ba.apply(ms).unstack().reset_index()
            s["features"], s["labels"] = f, lab
            rows.append(s)
    d = pd.concat(rows, ignore_index=True)
    models = ["Transformer", "RF-history", "RF", "probe"]
    names = {"Transformer": "Transformer", "RF": "RF", "RF-history": "RF-history", "probe": "Position probe"}
    titles = {"S4": r"$S_4$", "S4w": r"$S_{4w}$", "S4wnb": r"$S_{4wnb}$"}
    # r13 (P20): compact one-column layout, one row per model, one panel per feature setting, BA on the x-axis
    fig, axes = plt.subplots(1, 3, figsize=(COLW - 0.2, 1.6), sharey=True, layout="constrained")
    y = np.arange(len(models))
    for ax, f in zip(axes, FEATS12):
        for j, lab in enumerate(("original", "activity-aware")):
            e = d[(d.features == f) & (d.labels == lab)].set_index("model").reindex(models)
            dotrows(ax, y + (j - 0.5) * 0.32, e["mean"], e["sd"], PAIR[j]["color"], marker=PAIR[j]["fmt"], ms=3.5,
                    label=f"{lab} labels")
        ax.set_title(titles[f], loc="left"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0.68, 1.01); ax.set_xticks([0.7, 0.85, 1.0], ["0.7", "0.85", "1"])
    axes[0].set_yticks(y, [names[m] for m in models]); axes[0].set_ylim(len(models) - 0.5, -0.5)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("Balanced accuracy", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    legend_top(fig, h, l, 2)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.06)
    save(fig, out, "fig_v2_transformer_vs_rf", d)


def fig_uda(out):
    rows, refs = [], []
    for p, _ in PAIRS:
        for key, lab in (("uda", "original"), ("uda_active", "activity-aware")):
            path = run(key, p=p)
            e = pd.read_csv(os.path.join(path, "uda_epochs.csv"))
            s = e.groupby(["method", "epoch"]).target_f1.apply(ms).unstack().reset_index()
            s["pair"], s["labels"] = p, lab
            rows.append(s)
            u = pd.read_csv(os.path.join(path, "uda.csv"))
            r = u.groupby("method").target_f1.apply(ms).unstack().reset_index()
            r["pair"], r["labels"] = p, lab
            refs.append(r)
    d, ref = pd.concat(rows, ignore_index=True), pd.concat(refs, ignore_index=True)
    fig, axes = plt.subplots(2, 4, figsize=(FULLW - 0.2, 3.5), sharex=True, sharey=True, layout="constrained")
    for i, lab in enumerate(("original", "activity-aware")):
        for j, (p, title) in enumerate(PAIRS):
            ax = axes[i, j]
            for m in ("dann", "cdan"):
                e = d[(d.pair == p) & (d.labels == lab) & (d.method == m)].sort_values("epoch")
                c = METHOD_COLOR[m.upper()]
                ax.plot(e.epoch, e["mean"], color=c, label=m.upper(), marker="o" if m == "dann" else "s", ms=2.6)   # r13
                ax.fill_between(e.epoch, e["mean"] - e["sd"], e["mean"] + e["sd"], color=c, alpha=0.15, lw=0)
            for m, ls, name in (("source_only", "--", "source only"), ("target_sup", ":", "target supervised")):
                v = ref[(ref.pair == p) & (ref.labels == lab) & (ref.method == m)]["mean"]
                if len(v):
                    ax.axhline(float(v.iloc[0]), color=INK2, lw=1, ls=ls, label=name)
            if i == 0:
                ax.set_title(title, loc="left")
            if j == 0:
                ax.set_ylabel(f"Target F1\n({lab} labels)")
            if i == 1:
                ax.set_xlabel("Adaptation epoch")
    axes[0, 0].set_ylim(0, 1.02)
    h, l = axes[0, 0].get_legend_handles_labels()
    legend_top(fig, h, l, 4)
    save(fig, out, "fig_uda_target_f1_by_epoch", d)


def fig_latency(out):
    l = pd.read_csv(os.path.join(run("exp02"), "latency.csv"))
    l = l[(l.setting == "S4") & (l.threads == 1)]
    # r11: no pair, and no method in colour outside the adaptation figure: neutral inks, one marker per model, named in
    # the legend on top (the Transformer, the costliest model, in the darker ink)
    order = ["Transformer", "RF", "LightGBM", "XGBoost", "CatBoost", "LogReg"]
    sty = {"Transformer": dict(marker="o", color=INK, lw=1.5), "RF": dict(marker="s", color=INK2, lw=1),
           "LightGBM": dict(marker="^", color=INK2, lw=1), "XGBoost": dict(marker="v", color=INK2, lw=1),
           "CatBoost": dict(marker="D", color=INK2, lw=1), "LogReg": dict(marker="x", color=INK2, lw=1)}
    fig, ax = plt.subplots(figsize=(COLW - 0.2, 2.5), layout="constrained")
    for m in order:
        d = l[l.model == m].sort_values("batch_flows")
        ax.plot(d.batch_flows, d.median_ms, label=m, ms=3.5, **sty[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Flows classified in one 1-s window"); ax.set_ylabel("Median latency per window (ms)")
    h, lb = ax.get_legend_handles_labels()
    legend_top(fig, h, lb, 3)
    save(fig, out, "fig_inference_latency_per_window", l)


def dotrows(ax, y, mean, sd, color, marker="o", ms=4.2, **kw):
    """One mean +- SD (over seeds) per row, horizontal."""
    ax.errorbar(mean, y, xerr=sd, fmt=marker, color=color, mfc=color, mec=color, ms=ms, lw=1, capsize=1.6,
                capthick=0.8, zorder=3, **kw)


def fig_benign_alarms(out):
    """(a) v2 without byte-derived features, activity-aware labels, configuration split: FPR on benign UDP and on benign
    TCP records per model, per-record tree models on S4nb and S4wnb, the two history models on S4wnb (EXP13's filters:
    pooled / config / eval all for EXP09a, unit record for EXP12; EXP12's RF equals EXP09a's S4wnb RF).
    r11: one panel per benign class; blue circle = per-record model, orange square = model that sees a flow's history."""
    g = pd.read_csv(os.path.join(run("nb_active"), "grid.csv"))
    g = g[(g.pooling == "pooled") & (g.protocol == "config") & (g["eval"] == "all") & g.model.isin(MODELS[:4])]
    r = pd.read_csv(os.path.join(run("exp12_active", f="S4wnb"), "results.csv"))
    r = r[(r.unit == "record") & r.model.isin(["RF-history", "Transformer"])].assign(setting="S4wnb")
    cols = ["setting", "model", "seed", "fpr_benign_udp", "fpr_tcp"]
    d = pd.concat([g[cols], r[cols]], ignore_index=True)
    a = d.groupby(["setting", "model"]).agg(n_seeds=("seed", "nunique"), udp_mean=("fpr_benign_udp", "mean"),
                                            udp_sd=("fpr_benign_udp", "std"), tcp_mean=("fpr_tcp", "mean"),
                                            tcp_sd=("fpr_tcp", "std")).reset_index()
    rows = [("S4wnb", m) for m in ("RF-history", "Transformer", "RF", "XGBoost", "LightGBM", "CatBoost")] + \
           [("S4nb", m) for m in ("RF", "XGBoost", "LightGBM", "CatBoost")]
    a = a.set_index(["setting", "model"]).loc[rows].reset_index()
    y = np.array([0, 1, 2, 3, 4, 5, 6.4, 7.4, 8.4, 9.4])
    hist = {"RF-history", "Transformer"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COLW - 0.2, 2.3), sharey=True, layout="constrained")
    for yi, (_, e) in zip(y, a.iterrows()):
        st = PAIR[1] if e.model in hist else PAIR[0]
        dotrows(a1, yi, e.udp_mean, e.udp_sd, st["color"], marker=st["fmt"], ms=3.8)
        dotrows(a2, yi, e.tcp_mean, e.tcp_sd, st["color"], marker=st["fmt"], ms=3.8)
    labels = [f"{m}, " + (r"$S_{4wnb}$" if s == "S4wnb" else r"$S_{4nb}$") for s, m in rows]
    a1.set_yticks(y, labels); a1.invert_yaxis()
    a1.set_title("Benign UDP", loc="left"); a2.set_title("Benign TCP", loc="left")
    a1.set_xlim(0, 0.6); a1.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    a2.set_xlim(0, 0.12); a2.set_xticks([0, 0.05, 0.1], ["0", "0.05", "0.1"])
    for ax in (a1, a2):
        ax.set_xlabel("False positive rate")
        ax.grid(axis="y", visible=False)
        ax.axhline(5.7, color=GRID, lw=0.8)
    a2.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], ls="", marker=PAIR[0]["fmt"], color=BLUE, ms=3.8),
         plt.Line2D([], [], ls="", marker=PAIR[1]["fmt"], color=ORANGE, ms=3.8)]
    legend_top(fig, h, ["per record", "with flow history"], 2)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.03)
    save(fig, out, "fig_v2_benign_alarms_by_class", a)


CARD_ROWS = [("card_v2_calib_none", "CARD"), ("RF-history_nolen", "RF-history"), ("Transformer", "Transformer"),
             ("RF_nolen", "RF"), ("XGBoost_nolen", "XGBoost"), ("LightGBM_nolen", "LightGBM"),
             ("CatBoost_nolen", "CatBoost"), ("LogReg_nolen", "LogReg"), ("count_frozen", "Count-only"),
             ("LUCID_raw", "LUCID raw (97%)"), ("LUCID_masked", "LUCID masked (97%)"), ("Entropy", "Entropy"),
             ("iForest_masked", "Isol. forest, masked"), ("SecCDAN_raw", "Sec-CDAN raw (23%)"),
             ("Kitsune_raw", "Kitsune raw (subset)")]


def fig_card_sealed(out):
    """(b) Sealed test set of NSB-2P (EXP19r): false alarms per benign UDP host-hour at the C1 point (log axis) and
    weak-flood recall at the C2 point, mean +- SD over five split seeds. Percentages: share of units scored.
    r11: no pair, so one blue series; methods named on the axis."""
    m = pd.read_csv(os.path.join(run("exp19r"), "main_table.csv")).set_index("method")
    d = m.loc[[k for k, _ in CARD_ROWS], ["coverage_mean", "fa_h_udp_c1_mean", "fa_h_udp_c1_std", "c2_recall_mean",
                                          "c2_recall_std", "c1_fpr_udp_mean", "c1_fpr_udp_std"]].reset_index()
    d.insert(1, "label", [lab for _, lab in CARD_ROWS])
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COLW - 0.2, 2.95), sharey=True, layout="constrained")   # + 0.1-in save pad per side = COLW
    for yi, (_, e) in zip(y, d.iterrows()):
        dotrows(a1, yi, e.fa_h_udp_c1_mean, e.fa_h_udp_c1_std, BLUE)
        dotrows(a2, yi, e.c2_recall_mean, e.c2_recall_std, BLUE)
    a1.set_title("False alarms (C1)", loc="left"); a2.set_title("Weak floods (C2)", loc="left")
    a1.set_xscale("log"); a1.set_xlim(0.01, 2e4)
    a1.set_xticks([0.01, 1, 100, 1e4], ["0.01", "1", "100", r"$10^4$"])
    a1.set_xlabel("Alarms per benign\nUDP host-hour")
    a2.set_xlim(-0.05, 1.03); a2.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    a2.set_xlabel("Attack recall\n(weak floods)")
    a1.set_yticks(y, d.label); a1.invert_yaxis()
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
        ax.axhline(8.5, color=GRID, lw=0.8)
    a2.tick_params(axis="y", length=0)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.02)
    save(fig, out, "fig_card_sealed_alarms_recall", d)


def fig_card_cic(out):
    """(c) CIC-DDoS2019 test day 03-11 (EXP18 r2): share of the 493 benign units flagged at the P1 point and attack
    recall at the P2 point, per seed (ticks) and mean +- SD over five sampling seeds. At P2 the thresholds of CARD,
    RF-history and RF lie above every score, so they flag no unit (P2, which compares CARD with RF-history, is not
    evaluable); LUCID enters no criterion. r11: no pair, so one blue series; legend on top for the two marks."""
    s = pd.read_csv(os.path.join(run("exp18"), "per_seed.csv"))
    meths = [("CARD", "CARD"), ("RF-history", "RF-history"), ("RF", "RF"), ("LUCID", "LUCID raw (99%)")]
    rows = []
    for crit, col in (("P1", "fpr_benign"), ("P2", "recall")):
        for m, _ in meths:
            v = s[(s.method == m) & (s.criterion == crit)].sort_values("seed")
            rows.append(dict(criterion=crit, method=m, quantity=col, mean=v[col].mean(), sd=v[col].std(),
                             n_seeds=len(v), per_seed=" ".join(f"{x:.4f}" for x in v[col]),
                             thr_per_seed=" ".join(f"{x:.3g}" for x in v.thr)))
    d = pd.DataFrame(rows)
    y = np.arange(len(meths))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COLW - 0.2, 1.95), sharey=True, layout="constrained")   # + 0.1-in save pad per side = COLW
    for ax, crit in ((a1, "P1"), (a2, "P2")):
        for yi, (m, _) in zip(y, meths):
            e = d[(d.criterion == crit) & (d.method == m)].iloc[0]
            if crit == "P2" and m != "LUCID":
                # thresholds above every score (supplement): no unit flagged; the criterion covers CARD and RF-history only
                ax.text(0.5, yi, "not evaluable" if m != "RF" else "flags no unit", ha="center", va="center",
                        fontsize=6.5, color=INK2, style="italic")
                continue
            pts = [float(x) for x in e.per_seed.split()]
            ax.plot(pts, [yi - 0.28] * len(pts), "|", color=INK2, ms=4, mew=0.8, zorder=2)
            dotrows(ax, yi, e["mean"], e["sd"], BLUE)
        ax.set_xlim(-0.03, 1.12); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.grid(axis="y", visible=False)
    a1.set_yticks(y, [lab for _, lab in meths]); a1.set_ylim(len(meths) - 0.5, -0.6)
    a2.tick_params(axis="y", length=0)
    a1.set_title("Benign traffic (P1)", loc="left"); a2.set_title("Attacks (P2)", loc="left")
    a1.set_xlabel("Share of benign\nunits flagged"); a2.set_xlabel("Attack recall")
    h = [plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=4.2),
         plt.Line2D([], [], ls="", marker="|", color=INK2, ms=4, mew=0.8)]
    legend_top(fig, h, [r"mean $\pm$ SD", "one seed"], 2)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.02)
    save(fig, out, "fig_card_cic_p1_p2", d)


def fig_envelope(out):
    """r13 (P20): operating envelope, XGBoost, S4, original version: attack recall per held-out (N_udp, R_attack) cell
    (review_2026-11-09 tables.csv, rows "envelope", rebuilt column; one split per cell). Heatmap, one sequential hue
    (light = low recall), value printed in every cell."""
    t = pd.read_csv(os.path.join(run("review"), "tables.csv"))   # columns table, item, paper, rebuilt, diff
    t = t[t.table == "envelope"].copy()
    t["n_udp"] = t["item"].str.extract(r"N_udp (\d+)")[0].astype(int)
    t["rate"] = t["item"].str.extract(r", (\S+)$")[0]
    t["recall"] = t.rebuilt.astype(float)
    rates, ns = ["500Kbps", "1Mbps", "2Mbps"], sorted(t.n_udp.unique())
    z = t.pivot(index="n_udp", columns="rate", values="recall").reindex(index=ns, columns=rates).values
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fc"] + BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(COLW - 0.2, 1.2), layout="constrained")
    ax.imshow(z, cmap=cmap, vmin=0.4, vmax=1.0, aspect="auto")
    for i in range(len(ns)):
        for j in range(len(rates)):
            v = z[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white" if v > 0.8 else INK)
    ax.set_xticks(range(3), ["500 kbps", "1 Mbps", "2 Mbps"]); ax.set_yticks(range(len(ns)), [f"{n:,}" for n in ns])
    ax.set_xlabel(r"Rate per attacker $R_{attack}$"); ax.set_ylabel(r"Attackers $N_{udp}$")
    ax.grid(False); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, out, "fig_operating_envelope", t[["item", "n_udp", "rate", "recall"]])


def fig_card_criteria(out):
    """r13 (P20): CARD's five criteria on the sealed test set (EXP19r criteria_final.json), one panel per criterion and
    quantity with its own axis: CARD (blue circle) and, where the criterion compares them, RF-history (orange square),
    mean +- SD over five split seeds; the pass bound as a vertical bar, the pass side shaded. Bounds (CRITERIA.md C,
    B.3, "more than one seed SD" = the difference of the means exceeds the larger SD): C1 CARD below
    min(0.7 x lower mean of RF-history and Transformer, each mean minus the larger SD); C2 CARD above each of RF-history,
    Transformer and count-only mean plus the larger SD; C3 BA not below RF-history minus the larger SD, benign-TCP FPR
    not above RF-history plus the larger SD; C4 100 ms; C5 0.90. The binding comparator is RF-history in C1-C3."""
    import json
    c = json.load(open(os.path.join(run("exp19r"), "criteria_final.json")))
    card1, rf1, tr1 = c["C1"]["card_v2"], c["C1"]["rf_history"], c["C1"]["transformer"]
    b1 = min(0.7 * min(rf1[0], tr1[0]), rf1[0] - max(rf1[1], card1[1]), tr1[0] - max(tr1[1], card1[1]))
    c2 = c["C2"]; card2 = c2["card_v2_calib_none"]
    b2 = max(c2[k][0] + max(c2[k][1], card2[1]) for k in ("RF-history_nolen", "Transformer", "count_frozen"))
    ba, ft = c["C3"]["ba"], c["C3"]["fpr_tcp"]
    b3a = ba["rf_history"][0] - max(ba["rf_history"][1], ba["card_v2"][1])
    b3b = ft["rf_history"][0] + max(ft["rf_history"][1], ft["card_v2"][1])
    rows = [("C1", "Benign-UDP FPR", card1, rf1, b1, "below", (1e-5, 0.3), "log", None),
            ("C2", "Weak-flood recall", card2, c2["RF-history_nolen"], b2, "above", (0.6, 1.0), "linear", [0.6, 0.8, 1.0]),
            ("C3", "BA", ba["card_v2"], ba["rf_history"], b3a, "above", (0.99, 1.0), "linear",
             [0.99, 0.995, 1.0]),
            ("C3", "Benign-TCP FPR", ft["card_v2"], ft["rf_history"], b3b, "below", (-0.0006, 0.016), "linear",
             [0, 0.005, 0.01, 0.015]),
            ("C4", "p99 time (ms)", [c["C4"]["p99_ms"], 0.0], None, 100.0, "below", (0, 110), "linear", [0, 50, 100]),
            ("C5", "Max. lookup BA", [c["C5"]["ii_max_nonvolume"]["ba"], 0.0], None, 0.90, "below", (0.5, 1.0),
             "linear", [0.5, 0.75, 1.0])]
    # r13: two columns of three panels (C1 C2 / C3 BA, C3 TCP FPR / C4 C5), each with its own axis
    fig, axs = plt.subplots(3, 2, figsize=(COLW - 0.2, 1.95), layout="constrained")
    axes = axs.ravel()
    data = []
    for ax, (crit, q, cv, rv, bound, side, xl, sc, ticks) in zip(axes, rows):
        ax.set_xscale(sc)
        if ticks:
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xlim(*xl); ax.set_ylim(-0.6, 0.6); ax.set_yticks([])
        lo, hi = (xl[0], bound) if side == "below" else (bound, xl[1])
        ax.axvspan(lo, hi, color="#eef4fc", lw=0, zorder=0)
        ax.axvline(bound, color=INK, lw=1.2, zorder=2)
        if rv is not None:
            dotrows(ax, -0.18, rv[0], rv[1], ORANGE, marker="s", ms=3.6)
        dotrows(ax, 0.18 if rv is not None else 0, cv[0], cv[1] if cv[1] else None, BLUE, marker="o", ms=3.8)
        ok = cv[0] < bound if side == "below" else cv[0] > bound
        ax.set_title(f"{crit}  {q}", loc="left", fontsize=7.5, pad=2)
        ax.text(1.0, 1.02, "pass" if ok else "fail", transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                color=INK, fontweight="bold")
        ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.tick_params(axis="x", pad=1)
        data.append(dict(criterion=crit, quantity=q, card_mean=cv[0], card_sd=cv[1],
                         rf_history_mean=None if rv is None else rv[0], rf_history_sd=None if rv is None else rv[1],
                         bound=bound, pass_side=side, passed=ok))
    axes[0].set_xticks([1e-5, 1e-3, 1e-1], [r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"])
    axes[0].minorticks_off()
    h = [plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=3.8),
         plt.Line2D([], [], ls="", marker="s", color=ORANGE, ms=3.6),
         plt.Line2D([], [], color=INK, lw=1.2),
         plt.matplotlib.patches.Patch(color="#eef4fc")]
    legend_top(fig, h, ["CARD", "RF-history", "pass bound", "pass side"], 4)
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.02, w_pad=0.02, wspace=0.06)
    save(fig, out, "fig_card_criteria", pd.DataFrame(data))


def fig_topology(out):
    """Fig. 1 (C01): the v2 topology drawn in TikZ (figures/tikz/fig_topology_v2.tex), compiled here (pdflatex) and
    rasterised (pdftoppm, 300 dpi) so the run folder holds the exact PDF the tex includes."""
    import shutil, subprocess
    src = os.path.join(TIKZ, "fig_topology_v2.tex")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", out, src],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", os.path.join(out, "fig_topology_v2.pdf"),
                    os.path.join(out, "fig_topology_v2")], check=True)
    shutil.copy(src, os.path.join(out, "fig_topology_v2.tex"))
    for ext in (".aux", ".log"):
        if os.path.exists(os.path.join(out, "fig_topology_v2" + ext)):
            os.remove(os.path.join(out, "fig_topology_v2" + ext))
    print("wrote fig_topology_v2", flush=True)


def fig_correlation(out):
    """|Pearson r| of each released behaviour feature with the label (review_2026-11-09/figures/correlation.csv),
    redrawn with the manuscript symbols (replaces feature_correlation.png, which labels G_TCP)."""
    c = pd.read_csv(os.path.join(run("review"), "figures", "correlation.csv")).sort_values("abs_r")
    fig, ax = plt.subplots(figsize=(COLW - 0.2, 2.3), layout="constrained")   # r11: print width, one blue series
    y = np.arange(len(c))
    ax.barh(y, c.abs_r, height=0.55, color=BLUE)
    for yi, v in zip(y, c.abs_r):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, [SYMBOL[f].split(" (")[0] for f in c.feature])
    ax.set_xlim(0, 0.45); ax.set_xlabel("|Pearson r| with the class label")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_feature_correlation", c.sort_values("abs_r", ascending=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    figs = {"tcp": fig_tcp, "profiles": fig_profiles, "labels": fig_label_variants, "transformer": fig_transformer,
            "uda": fig_uda, "latency": fig_latency, "topology": fig_topology, "correlation": fig_correlation,
            "alarms": fig_benign_alarms, "card": fig_card_sealed, "cic": fig_card_cic,
            "envelope": fig_envelope, "criteria": fig_card_criteria}
    for k, f in figs.items():
        if not a.only or k in a.only.split(","):
            f(a.out)


if __name__ == "__main__":
    main()
