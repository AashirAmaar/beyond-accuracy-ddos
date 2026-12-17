#!/usr/bin/env python3
"""EXP09a: the framework's audit, split protocols and feature settings on v2 (experiments/EXP09a_framework_on_v2.md).

    python3 analysis/framework_v2.py --out results/<run> [--parts audit,grid] [--poolings pooled,udp,syn]
        [--protocols row,scenario,config] [--settings S1,S2,S3,S4,S3w,S4w] [--models ...] [--seeds ...] [--threads 16]

Data: all of v2 (432 scenarios, no 20% sample; plan §2), common.add_keys with v2's extra configuration keys
(216 configuration groups). Benign classes from `src_role` (tcp_client = forward TCP, server/TCP = ACK flows,
voip/video and server/UDP = benign UDP); `src_role` itself is never a feature (label proxy).
Feature settings:
  S1, S2   common.features on the RELEASED column set only (v2's extra columns, addresses, ports excluded)
  S3, S4   common.features (cumulative released definitions; S3 includes the released G_TCP)
  S3w      b_tx, b_rx, theta, lost packets, goodput_app, loss_win, delay_win, jitter_win (per-window definitions)
  S4w      S3w without goodput_app
  S4wnb    S4w without the byte-derived columns (b_tx, b_rx, theta): lost packets, loss_win, delay_win, jitter_win
           (author, 2026-11-20: a v2 setting without byte counts; EXP09a plan §7c). Selected by name only.
  S4nb     S4 without b_tx, b_rx, theta (cumulative released definitions: lost packets, loss rate, delay, jitter).
           Selected by name only.
Labels (--labels): `original` = the generator's labels; `active` (author, 2026-11-19) = activity-aware: attacker
windows in which the attacker sent nothing (tx_bytes_window == 0, mostly post-attack windows) are dropped from
training and test, so an attack record always carries attack traffic. Benign records are unchanged.
Parts
  audit  audit.json, audit_lookup.csv: benign-UDP lookup rule (all UDP records; held-out configurations per seed),
         zero-traffic attack records, columns identical to / determining the label, flow-position rules (EXP01 G8),
         a protocol-only rule; each pooled and per attack kind
  grid   grid.csv: pooling (pooled / udp / syn training data) x protocol x seed x setting x model, one row per fit
         and evaluation subset (`eval`: all, and per attack kind for pooled fits), common.metrics + FPR per benign
         class; grid_windows.csv: common.per_window (windows 0-13); friedman.csv. Resumable (fits in grid.csv skipped).
  colaudit  audit_columns.csv (EXP09a plan §7c): per column, held-out (config split, each seed, learned on the training
         part only) (a) the benign-value lookup (a record is attack if its value never occurs among benign training
         records of the subset) and (b) the best one-feature threshold rule (fitted on train, scored on test); F1, BA,
         benign recall, share of test values seen in training; threshold rules chosen by F1 (as the released audit) and by BA. Subsets: udp = UDP records (attacker vs benign UDP);
         syn_tcp = TCP records of SYN scenarios, attacker vs forward TCP (tcp_client). Byte columns kept as reference.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import MODELS, SEEDS, add_keys, deterministic, features, load, make_model, metrics, per_window, split

RELEASED_COLUMNS = ["scenario_id", "seed", "n_tcp", "n_attackers", "attack_rate", "attack_type", "attack_duration",
                    "attack_start", "attack_stop", "bandwidth", "delay", "packet_size", "flow_id", "protocol",
                    "window_start", "window_end", "tx_bytes_window", "rx_bytes_window", "throughput_mbps",
                    "lost_packets_window", "duration_seconds", "tcp_goodput_mbps", "packet_loss_rate", "delay_seconds",
                    "jitter_seconds", "phase", "label", "attack_flag", "dataset_source"]   # data/cache/original.parquet
S3W = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window", "goodput_app_mbps", "loss_win",
       "delay_win_s", "jitter_win_s"]
S4W = [c for c in S3W if c != "goodput_app_mbps"]
SETTINGS_V2 = ["S1", "S2", "S3", "S4", "S3w", "S4w"]      # the default grid (unchanged)
BYTE_COLUMNS = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps"]
EXTRA_SETTINGS = {"S4wnb": [c for c in S4W if c not in BYTE_COLUMNS],
                  "S4nb": [c for c in common.S4 if c not in BYTE_COLUMNS]}   # by name only (--settings)
AUDIT_COLUMNS = BYTE_COLUMNS + ["lost_packets_window", "loss_win", "delay_win_s", "jitter_win_s",
                                "packet_loss_rate", "delay_seconds", "jitter_seconds"]
CLASSES = ("benign_tcp_fwd", "benign_tcp_rev", "benign_udp")
KEY = ["pooling", "protocol", "seed", "setting", "model"]


def activity_aware(df, labels="active", name=""):
    """Activity-aware labels (author, 2026-11-19): drop attacker records whose attacker sent nothing in the window
    (attack_flag == 1 and tx_bytes_window <= 0). Benign records unchanged. Used by EXP09a, EXP06, EXP11, EXP12."""
    if labels == "original":
        return df
    assert labels == "active", labels
    inactive = (df.attack_flag == 1).to_numpy() & (df.tx_bytes_window <= 0).to_numpy()
    print(f"activity-aware labels{' (' + name + ')' if name else ''}: dropping {int(inactive.sum()):,} of "
          f"{int((df.attack_flag == 1).sum()):,} attacker records with no traffic; {int((~inactive).sum()):,} records kept",
          flush=True)
    return df[~inactive].reset_index(drop=True)


def load_v2(labels="original"):
    df = activity_aware(add_keys(load("v2")), labels, "v2")
    role, proto = df.src_role.astype(str), df.protocol.astype(str)
    cls = np.select([role == "attacker", role == "tcp_client", (role == "server") & (proto == "TCP")],
                    ["attack", "benign_tcp_fwd", "benign_tcp_rev"], "benign_udp")
    df["cls"] = pd.Categorical(cls)
    assert ((df.cls == "attack") == (df.y == 1)).all(), "src_role and label disagree"
    assert df.config_group.nunique() == 216, df.config_group.nunique()
    return df


def features_v2(df, setting):
    if setting in ("S1", "S2"):
        cols = [c for c in RELEASED_COLUMNS if c in df.columns] + ["y", "config_group"]
        return features(df[cols], setting)
    if setting in ("S3", "S4"):
        return features(df, setting)
    if setting in EXTRA_SETTINGS:
        return df[EXTRA_SETTINGS[setting]]
    return df[{"S3w": S3W, "S4w": S4W}[setting]]


def with_threads(m, k):
    """Cap a model's threads (parallel jobs share the machine). Called before fit."""
    if k <= 0:
        return m
    from sklearn.pipeline import Pipeline
    est = m.steps[-1][1] if isinstance(m, Pipeline) else m
    name = type(est).__name__
    if name == "CatBoostClassifier":
        est.set_params(thread_count=k)
    elif hasattr(est, "n_jobs"):
        est.set_params(n_jobs=k)
    return m


def f1(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def best_threshold(x, y):
    """Best F1 of the rules x >= t and x < t over all thresholds t (as v2_pilot / EXP01 G8); also that rule's BA."""
    best = (0.0, None, None)
    for t in np.unique(x):
        for name, p in ((f">={t}", x >= t), (f"<{t}", x < t)):
            if f1(y, p) > best[0]:
                best = (f1(y, p), name, p)
    y = np.asarray(y, bool); p = best[2]
    return best[0], best[1], float((p[y].mean() + (~p[~y]).mean()) / 2)


def threshold_rule(x, y, criterion="f1"):
    """Best rule x >= t or x < t on training data by F1 or BA (all thresholds; NaN never fires), vectorised.
    Returns (kind, t)."""
    x = np.asarray(x, float); y = np.asarray(y, np.int64)
    ok = ~np.isnan(x); P = int(y[ok].sum()); FN0 = int(y.sum()) - P
    xs, ys = x[ok], y[ok]
    o = np.argsort(xs, kind="stable"); xs, ys = xs[o], ys[o]
    last = np.r_[np.nonzero(np.diff(xs))[0], len(xs) - 1]
    pos_le, neg_le = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    pos_lt, neg_lt = np.r_[0, pos_le[:-1]], np.r_[0, neg_le[:-1]]
    pos_ge, neg_ge = P - pos_lt, (len(ys) - P) - neg_lt
    best = (-1.0, ">=", -np.inf)
    for tp, fp, kind in ((pos_ge, neg_ge, ">="), (pos_lt, neg_lt, "<")):
        if criterion == "f1":
            f = np.where(tp > 0, 2 * tp / (2 * tp + fp + (P + FN0 - tp)), 0.0)
        else:
            nb = len(y) - (P + FN0)
            f = (tp / max(P + FN0, 1) + (nb - fp) / max(nb, 1)) / 2
        i = int(np.argmax(f))
        if f[i] > best[0]:
            best = (float(f[i]), kind, float(xs[last][i]))
    return best[1], best[2]


def column_audit(df, out):
    """audit_columns.csv: held-out per-column lookup and threshold rules (module docstring, part colaudit)."""
    def scores(y, p):
        y = np.asarray(y, bool); p = np.asarray(p, bool)
        rec = p[y].mean() if y.any() else np.nan; ben = (~p[~y]).mean() if (~y).any() else np.nan
        return {"f1": f1(y, p), "ba": float((rec + ben) / 2), "recall": float(rec), "benign_recall": float(ben)}
    subsets = {"udp": (df.protocol.astype(str) == "UDP").to_numpy(),
               "syn_tcp": ((df.attack_kind.astype(str) == "syn") & (df.protocol.astype(str) == "TCP")
                           & df.cls.isin(["attack", "benign_tcp_fwd"])).to_numpy()}
    rows = []
    for seed in SEEDS:
        tr, te = split(df, "config", seed)
        trm, tem = np.zeros(len(df), bool), np.zeros(len(df), bool)
        trm[tr] = True; tem[te] = True
        for sub, m in subsets.items():
            a, b = df[m & trm], df[m & tem]
            for c in AUDIT_COLUMNS:
                xa, xb = a[c].to_numpy(np.float64), b[c].to_numpy(np.float64)
                known_benign = np.unique(xa[a.y.to_numpy() == 0])
                p_lookup = ~np.isin(xb, known_benign)
                seen = float(np.isin(xb, np.unique(xa)).mean())
                cands = [("benign_value_lookup", p_lookup)]
                for crit in ("f1", "ba"):
                    kind, t = threshold_rule(xa, a.y.to_numpy(), crit)
                    cands.append((f"threshold_{crit} {kind}{t:.6g}", (xb >= t) if kind == ">=" else (xb < t)))
                for rule, p in cands:
                    rows.append({"labels": "", "seed": seed, "subset": sub, "column": c,
                                 "byte_column": c in BYTE_COLUMNS, "rule": rule.split()[0], "rule_detail": rule,
                                 "n_train": len(a), "n_test": len(b), "test_attack_share": float(b.y.mean()),
                                 "test_values_seen_in_train": seen} | scores(b.y, p))
        print(f"column audit seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def audit(df, out, a_labels="original"):
    r = {"labels": a_labels, "records": len(df), "scenarios": int(df.scenario_id.nunique()), "configurations": int(df.config_group.nunique()),
         "records_by_class": df.cls.value_counts().astype(int).to_dict()}
    lookup_rows = []
    for pool, d in [("pooled", df)] + [(k, df[df.attack_kind == k]) for k in ("udp", "syn")]:
        a = {}
        udp = d[d.protocol == "UDP"]
        ben = udp[udp.y == 0]
        vals = ben.tx_bytes_window.value_counts()
        a["udp_records"] = len(udp)
        a["benign_udp_records"] = len(ben)
        a["benign_udp_distinct_tx"] = int(len(vals))
        lk = lambda known, f: (~f.tx_bytes_window.isin(known)).to_numpy()
        a["lookup_f1_all_udp"] = f1(udp.y, lk(vals.index, udp)) if udp.y.any() else None
        held = []
        for seed in SEEDS:
            tr, te = split(d.reset_index(drop=True), "config", seed)
            dd = d.reset_index(drop=True)
            train, test = dd.iloc[tr], dd.iloc[te]
            known = train.loc[(train.protocol == "UDP") & (train.y == 0), "tx_bytes_window"].unique()
            tu = test[test.protocol == "UDP"]
            held.append(f1(tu.y, lk(known, tu)) if tu.y.any() else None)
            lookup_rows.append({"pooling": pool, "seed": seed, "test_udp_records": len(tu), "lookup_f1": held[-1]})
        a["lookup_f1_heldout_configs_per_seed"] = held
        att = d[d.y == 1]
        a["attack_records"] = len(att)
        a["attack_tx0_share"] = float((att.tx_bytes_window == 0).mean())
        a["attack_tx0_share_by_phase"] = att[att.tx_bytes_window == 0].phase.astype(str).value_counts().astype(int).to_dict()
        fl = d.groupby(["scenario_id", "flow_id"], observed=True).agg(
            y=("y", "first"), first=("window_start", "min"), n=("window_start", "size"))
        for col in ("first", "n"):
            b, rule, ba = best_threshold(fl[col].to_numpy(), fl.y.to_numpy())
            a[f"flow_rule_{col}_f1"], a[f"flow_rule_{col}"], a[f"flow_rule_{col}_ba"] = float(b), rule, ba
        a["flows"] = len(fl)
        a["protocol_rule_udp_is_attack_f1"] = f1(d.y, (d.protocol == "UDP").to_numpy())
        a["protocol_rule_udp_is_attack_ba"] = float(
            ((d.protocol == "UDP")[d.y == 1].mean() + (d.protocol != "UDP")[d.y == 0].mean()) / 2)
        r[pool] = a
    # columns that reproduce the label (one-to-one) or determine it (each value has one label)
    same, determine = [], {}
    for c in df.columns:
        if c in ("label", "y", "attack_flag", "cls"):
            continue
        v = df[c].astype(str) if df[c].dtype.name == "category" else df[c]
        t = pd.DataFrame({"c": v, "y": df.y})
        per_value = t.groupby("c", observed=True).y.nunique()
        if per_value.max() == 1:
            nv = len(per_value)
            if t.groupby("y").c.nunique().max() == 1:
                same.append(c)
            determine[c] = int(nv)
    r["columns_identical_to_label"] = same
    r["columns_determining_label_distinct_values"] = determine
    json.dump(r, open(os.path.join(out, "audit.json"), "w"), indent=1, default=str)
    pd.DataFrame(lookup_rows).to_csv(os.path.join(out, "audit_lookup.csv"), index=False)
    print(json.dumps(r, indent=1, default=str)[:6000], flush=True)


def grid(df, a):
    res_path, win_path = os.path.join(a.out, "grid.csv"), os.path.join(a.out, "grid_windows.csv")
    done = set()
    if os.path.exists(res_path):
        done = set(map(tuple, pd.read_csv(res_path)[KEY].astype(str).values))
    for pool in a.poolings.split(","):
        d = df if pool == "pooled" else df[df.attack_kind == pool].reset_index(drop=True)
        print(f"{pool}: {len(d):,} records, {d.scenario_id.nunique()} scenarios, {d.config_group.nunique()} configurations",
              flush=True)
        for protocol in a.protocols.split(","):
            for seed in map(int, a.seeds.split(",")):
                tr, te = split(d, protocol, seed)
                test = d.iloc[te]
                ytr = d["y"].iloc[tr]
                evals = [("all", np.ones(len(te), bool))]
                if pool == "pooled":
                    evals += [(k, (test.attack_kind == k).to_numpy()) for k in ("udp", "syn")]
                cls = test.cls.to_numpy()
                for setting in a.settings.split(","):
                    X = features_v2(d, setting)   # built per setting and freed: keeps peak memory low
                    Xtr, Xte = X.iloc[tr], X.iloc[te]
                    del X
                    for model in a.models.split(","):
                        key = (pool, protocol, str(seed), setting, model)
                        if key in done:
                            continue
                        t0 = time.time()
                        m = deterministic(with_threads(make_model(model), a.threads).fit(Xtr, ytr))
                        t1 = time.time()
                        pred = np.asarray(m.predict(Xte)).astype(int)
                        rows = []
                        for ev, msk in evals:
                            row = dict(zip(KEY, key)) | {"labels": a.labels, "eval": ev, "n_train": len(tr), "fit_s": t1 - t0,
                                                         "threads": a.threads}
                            row |= metrics(test[msk], pred[msk])
                            for c in CLASSES:
                                sel = msk & (cls == c)
                                row[f"fpr_{c}"] = float(pred[sel].mean()) if sel.any() else np.nan
                                row[f"n_{c}"] = int(sel.sum())
                            rows.append(row)
                        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
                        w = per_window(test, pred)
                        for k, v in zip(KEY, key):
                            w[k] = v
                        w.to_csv(win_path, mode="a", header=not os.path.exists(win_path), index=False)
                        r0 = rows[0]
                        print(f"{' '.join(key)}  F1 {r0['f1']:.4f}  BA {r0['ba']:.4f}  FPR fwd {r0['fpr_benign_tcp_fwd']:.4f}"
                              f" udp {r0['fpr_benign_udp']:.4f}  {t1 - t0:.0f}s", flush=True)
    friedman(a.out)


def friedman(out):
    from scipy.stats import friedmanchisquare
    g = pd.read_csv(os.path.join(out, "grid.csv"))
    g = g[g["eval"] == "all"]
    rows = []
    for (pool, proto, setting), d in g.groupby(["pooling", "protocol", "setting"]):
        piv = d.pivot_table(index="seed", columns="model", values="f1")
        piv = piv.dropna()
        if piv.shape[1] >= 3 and len(piv) >= 2:
            p = friedmanchisquare(*[piv[c] for c in piv.columns]).pvalue
            rows.append({"pooling": pool, "protocol": proto, "setting": setting, "blocks": len(piv),
                         "models": piv.shape[1], "p": p, "mean_rank": json.dumps(
                             piv.rank(axis=1, ascending=False).mean().round(2).to_dict())})
    pd.DataFrame(rows).to_csv(os.path.join(out, "friedman.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--parts", default="audit,grid")
    ap.add_argument("--poolings", default="pooled,udp,syn"); ap.add_argument("--protocols", default="row,scenario,config")
    ap.add_argument("--settings", default=",".join(SETTINGS_V2)); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS))); ap.add_argument("--threads", type=int, default=0,
                                                                                  help="threads per fit (0 = library default, all cores)")
    ap.add_argument("--v2-parquet", default="", help="smoke tests only: read v2 from this file")
    ap.add_argument("--labels", default="original", choices=["original", "active"])
    a = ap.parse_args()
    for st in a.settings.split(","):
        assert st in SETTINGS_V2 or st in EXTRA_SETTINGS, st
    os.makedirs(a.out, exist_ok=True)
    if a.v2_parquet:
        common.SOURCES["v2"] = os.path.abspath(a.v2_parquet)
    df = load_v2(a.labels)
    print(f"v2 ({a.labels} labels): {len(df):,} records, {df.scenario_id.nunique()} scenarios, {df.config_group.nunique()} configurations",
          flush=True)
    if "audit" in a.parts.split(","):
        audit(df, a.out, a.labels)
    if "colaudit" in a.parts.split(","):
        ca = column_audit(df, a.out)
        ca["labels"] = a.labels
        ca.to_csv(os.path.join(a.out, "audit_columns.csv"), index=False)
        print(ca.groupby(["subset", "column", "rule"])[["f1", "ba", "benign_recall"]].mean().round(4).to_string(), flush=True)
    if "grid" in a.parts.split(","):
        grid(df, a)


if __name__ == "__main__":
    main()
