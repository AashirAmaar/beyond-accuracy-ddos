#!/usr/bin/env python3
"""EXP09b modelling part: the framework's audit and split protocols on CIC-DDoS2019 (experiments/EXP09b_cicddos2019.md).

    python3 -I analysis/cicddos2019_models.py --out results/<run> [--sample data/cicddos2019/sample.parquet]
                                              [--parts audit,models] [--threads 8] [--block-min 5]

Input: the stratified sample written by `cicddos2019.py --parts sample` (all benign flows, about 50,000 per day and
attack label). One record per bidirectional flow (CICFlowMeter); label y = (Label != BENIGN).
Features: every numeric CICFlowMeter column except the identifiers (Source/Destination IP and Port, Protocol,
Timestamp) and `Inbound` (all audited, never features), minus the columns that are constant in the sample.
Cleaning: +-inf -> NaN; NaN -> median of the training part of each split (fitted on training rows only).
Parts
  audit   audit.csv (check, result): records, classes, constant and duplicate columns, inf/NaN per column;
          audit_lookup.csv: identifier lookups (value -> majority training label; unseen value -> majority class),
          row split (seed 42) and cross-day; audit_single_feature.csv: best one-feature threshold rule per feature
          (F1, BA; fitted and scored on the whole sample, as the released audit)
  models  splits.csv: row (stratified 80/20), grouped (whole groups = day x Label x time block of --block-min minutes,
          GroupShuffleSplit 20% of groups) x common.SEEDS, and cross-day (train 01-12, test 03-11; one split) x the five
          models (common.make_model, threshold 0.5); metrics of common.metrics (fpr_tcp/fpr_udp = FPR on benign TCP/UDP
          flows) without alarms_per_hour (per-window quantity).
          splits_classes.csv: recall per test day and Label (benign: benign recall); cross-day with the class name
          shared by both days and whether it was seen in training.
  feature_map.csv (ours, cic_column, note): the alignment table for N3 (not used to pool data).
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # run with -I: the script directory is not on sys.path
from common import MODELS, SEEDS, deterministic, make_model, metrics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ID_COLUMNS = ["Source IP", "Destination IP", "Source Port", "Destination Port", "Protocol", "Timestamp"]
AUDIT_ONLY = ID_COLUMNS + ["Inbound"]
META = ["day", "member", "Label"]
PROTO = {6: "TCP", 17: "UDP"}


def canonical(label):
    """Class name shared by both days (01-12 uses DrDoS_ prefixes and UDP-lag)."""
    l = label.replace("DrDoS_", "")
    return "UDPLag" if l == "UDP-lag" else l


FEATURE_MAP = [
    ("tx_bytes_window (b_tx)", "Total Length of Fwd Packets", "per flow (whole flow or CICFlowMeter timeout), not per 1-s window; forward = flow initiator"),
    ("rx_bytes_window (b_rx)", "Total Length of Bwd Packets", "per flow, backward direction"),
    ("throughput_mbps (theta)", "Flow Bytes/s", "bytes per second over the flow's duration (x 8e-6 for Mb/s)"),
    ("lost_packets_window (p_lost)", "none", "CICFlowMeter measures no loss"),
    ("packet_loss_rate / loss_win (rho)", "none", "no loss counterpart"),
    ("delay_seconds / delay_win_s (delta)", "none", "no one-way delay; Flow IAT is inter-arrival time, not delay"),
    ("jitter_seconds / jitter_win_s (J)", "Flow IAT Std", "jitter-like only: spread of packet inter-arrival times at the capture point"),
    ("tcp_goodput_mbps / goodput_app_mbps (G)", "none", "no application-level byte count"),
    ("(packets)", "Total Fwd Packets, Total Backward Packets", "no packet-count feature in S1-S4"),
]


def load(path):
    s = pd.read_parquet(path)
    s["y"] = (s["Label"] != "BENIGN").astype(np.int8)
    s["protocol"] = s["Protocol"].map(PROTO).fillna("other")
    s["t"] = pd.to_datetime(s["Timestamp"])
    return s


def feature_columns(s):
    num = [c for c in s.columns if c not in AUDIT_ONLY + META + ["y", "protocol", "t"] and s[c].dtype.kind == "f"]
    x = s[num].replace([np.inf, -np.inf], np.nan)
    const = [c for c in num if x[c].nunique(dropna=False) <= 1]
    return [c for c in num if c not in const], const, num


def f1_ba(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    ba = (p[y].mean() + (~p[~y]).mean()) / 2
    return float(f1), float(ba)


def best_rule(x, y):
    """Best F1 over the rules x >= t and x < t (all thresholds; NaN never fires), vectorised by sorting."""
    x = np.asarray(x, float); y = np.asarray(y, np.int64)
    ok = ~np.isnan(x); P = int(y.sum()); N = len(y) - P
    xs, ys = x[ok], y[ok]
    o = np.argsort(xs, kind="stable"); xs, ys = xs[o], ys[o]
    last = np.r_[np.nonzero(np.diff(xs))[0], len(xs) - 1]           # last index of each distinct value
    pos_le = np.cumsum(ys)[last]; neg_le = np.cumsum(1 - ys)[last]   # x <= value
    pos_ge = ys.sum() - np.r_[0, pos_le[:-1]]; neg_ge = (1 - ys).sum() - np.r_[0, neg_le[:-1]]   # x >= value
    pos_lt = np.r_[0, pos_le[:-1]]; neg_lt = np.r_[0, neg_le[:-1]]  # x < value
    best = (0.0, None, 0.5)
    for tp, fp, kind in ((pos_ge, neg_ge, ">="), (pos_lt, neg_lt, "<")):
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + (P - tp)), 0.0)
        i = int(np.argmax(f1))
        if f1[i] > best[0]:
            ba = (tp[i] / P + (N - fp[i]) / N) / 2
            best = (float(f1[i]), f"{kind}{xs[last][i]:.6g}", float(ba))
    return best


def lookup(train_v, train_y, test_v):
    """Value -> majority training label; values unseen in training -> the training majority class."""
    t = pd.DataFrame({"v": train_v.to_numpy(), "y": train_y.to_numpy()})
    m = t.groupby("v").y.mean() >= 0.5
    default = bool(train_y.mean() >= 0.5)
    return test_v.map(m).fillna(default).astype(bool).to_numpy(), int(m.size)


def lookup_values(s, c):
    if c == "Timestamp":
        return s["t"].dt.hour * 60 + s["t"].dt.minute   # minute of day
    return s[c].astype(str)


def row_split(s, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(s))
    return train_test_split(idx, test_size=0.20, random_state=seed, stratify=s["Label"])


def groups(s, block_min):
    blk = (s["t"] - s["t"].dt.normalize()).dt.total_seconds() // (60 * block_min)
    return s["day"] + "|" + s["Label"] + "|" + blk.astype(int).astype(str)


def grouped_split(s, seed, g):
    from sklearn.model_selection import GroupShuffleSplit
    return next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(np.zeros(len(s)), groups=g))


def cross_day(s):
    idx = np.arange(len(s))
    return idx[(s["day"] == "01-12").to_numpy()], idx[(s["day"] == "03-11").to_numpy()]


def audit(s, feats, const, num, out):
    rows = [("records", len(s)), ("benign", int((s.y == 0).sum())), ("attack", int(s.y.sum())),
            ("records by day and label", json.dumps({f"{d} {l}": int(v) for (d, l), v in s.groupby(["day", "Label"]).size().items()})),
            ("numeric columns", len(num)), ("constant columns (dropped)", json.dumps(const)),
            ("features used", len(feats))]
    x = s[num]
    dup, seen = [], {}
    for c in [c for c in num if c not in const]:   # constant columns are trivially identical to each other
        h = pd.util.hash_pandas_object(x[c], index=False).sum()
        for d in seen.get(h, []):
            if x[c].equals(x[d]):
                dup.append([d, c]); break
        seen.setdefault(h, []).append(c)
    rows.append(("identical column pairs (kept)", json.dumps(dup)))
    inf = {c: int(np.isinf(x[c]).sum()) for c in num if np.isinf(x[c]).any()}
    nan = {c: int(x[c].isna().sum()) for c in num if x[c].isna().any()}
    rows += [("columns with +-inf (count)", json.dumps(inf)), ("columns with NaN (count)", json.dumps(nan)),
             ("Inbound mean by class", json.dumps(s.groupby("y").Inbound.mean().round(4).to_dict())),
             ("benign by protocol", json.dumps(s[s.y == 0].protocol.value_counts().to_dict()))]
    pd.DataFrame(rows, columns=["check", "result"]).to_csv(os.path.join(out, "audit.csv"), index=False)
    lk = []
    tr_r, te_r = row_split(s, 42); tr_d, te_d = cross_day(s)
    for c in AUDIT_ONLY:
        v = lookup_values(s, c)
        for name, tr, te in (("row_seed42", tr_r, te_r), ("cross_day", tr_d, te_d)):
            p, nv = lookup(v.iloc[tr], s.y.iloc[tr], v.iloc[te])
            f, b = f1_ba(s.y.iloc[te], p)
            lk.append({"column": c if c != "Timestamp" else "Timestamp (minute of day)", "split": name,
                       "train_values": nv, "f1": f, "ba": b})
    pd.DataFrame(lk).to_csv(os.path.join(out, "audit_lookup.csv"), index=False)
    sf = []
    xx = s[feats].replace([np.inf, -np.inf], np.nan)
    for c in feats:
        f, rule, b = best_rule(xx[c].to_numpy(), s.y.to_numpy())
        sf.append({"feature": c, "rule": rule, "f1": f, "ba": b})
    sf = pd.DataFrame(sf).sort_values("ba", ascending=False)
    sf.to_csv(os.path.join(out, "audit_single_feature.csv"), index=False)
    print(pd.DataFrame(lk).to_string(index=False), "\n", sf.head(10).to_string(index=False), flush=True)


def with_threads(m, k):
    from sklearn.pipeline import Pipeline
    est = m.steps[-1][1] if isinstance(m, Pipeline) else m
    if type(est).__name__ == "CatBoostClassifier":
        est.set_params(thread_count=k)
    elif hasattr(est, "n_jobs"):
        est.set_params(n_jobs=k)
    return m


def models(s, feats, a):
    from threadpoolctl import threadpool_limits
    res_path, cls_path = os.path.join(a.out, "splits.csv"), os.path.join(a.out, "splits_classes.csv")
    X = s[feats].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    y = s["y"].to_numpy()
    g = groups(s, a.block_min)
    plan = [("row", seed, *row_split(s, seed)) for seed in SEEDS]
    plan += [("grouped", seed, *grouped_split(s, seed, g)) for seed in SEEDS]
    plan += [("cross_day", -1, *cross_day(s))]
    rows, crow = [], []
    for proto, seed, tr, te in plan:
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr, Xte = X[tr].copy(), X[te].copy()
        for A in (Xtr, Xte):
            r, c = np.nonzero(np.isnan(A)); A[r, c] = med[c]
        test = s.iloc[te]
        seen = set(s.iloc[tr]["Label"].map(canonical))
        for model in a.models.split(","):
            t0 = time.time()
            m = with_threads(make_model(model), a.threads)
            with threadpool_limits(a.threads):
                m.fit(Xtr, y[tr]); fit_s = time.time() - t0
                deterministic(m)
                pred = (m.predict_proba(Xte)[:, 1] >= 0.5).astype(np.int8)
            r = {"protocol": proto, "seed": seed, "model": model, "n_train": len(tr),
                 "n_train_groups": int(g.iloc[tr].nunique()), "n_test_groups": int(g.iloc[te].nunique()),
                 "fit_s": round(fit_s, 1), "threads": a.threads} | metrics(test, pred)
            r.pop("alarms_per_hour", None)
            rows.append(r)
            t = pd.DataFrame({"day": test["day"].to_numpy(), "Label": test["Label"].to_numpy(), "y": y[te], "p": pred})
            for (day, lab), d in t.groupby(["day", "Label"]):
                hit = (d.p == d.y).mean()
                crow.append({"protocol": proto, "seed": seed, "model": model, "day": day, "Label": lab,
                             "class": canonical(lab), "seen_in_training": canonical(lab) in seen, "n": len(d),
                             "recall": float(hit)})
            print(f"{proto:9s} {seed:5d} {model:9s} F1 {r['f1']:.4f} BA {r['ba']:.4f} FPR {r['fpr']:.4f}  {fit_s:.0f}s",
                  flush=True)
            pd.DataFrame(rows).to_csv(res_path, index=False)
            pd.DataFrame(crow).to_csv(cls_path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", default=os.path.join(REPO, "data/cicddos2019/sample.parquet"))
    ap.add_argument("--parts", default="audit,models"); ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--block-min", type=int, default=5)
    ap.add_argument("--frac", type=float, default=1.0, help="smoke tests only: row fraction of the sample")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = load(a.sample)
    if a.frac < 1:
        s = s.sample(frac=a.frac, random_state=42).reset_index(drop=True)
    feats, const, num = feature_columns(s)
    print(f"{len(s):,} records, {len(feats)} features ({len(const)} constant dropped)", flush=True)
    pd.DataFrame(FEATURE_MAP, columns=["ours", "cic_column", "note"]).to_csv(os.path.join(a.out, "feature_map.csv"), index=False)
    if "audit" in a.parts:
        audit(s, feats, const, num, a.out)
    if "models" in a.parts:
        models(s, feats, a)
    print("done:", a.out, flush=True)


if __name__ == "__main__":
    main()
