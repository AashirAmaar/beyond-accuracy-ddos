#!/usr/bin/env python3
"""EXP17 tabular comparators on the capture-point 1-s flow windows (plan §2.5, §2.10; CRITERIA B.4; final-run code).

    python3 analysis/nsb2p_tabular.py reference --out <dir>          # default RF-history -> reference_recall.csv
    python3 analysis/nsb2p_tabular.py tune --model RF-history --input nolen --out <dir>   # writes the reference first
    python3 analysis/nsb2p_tabular.py tune --model XGBoost --input nolen --ref <RF-history tune dir> --out <dir>
    python3 analysis/nsb2p_tabular.py final --model RF-history --input nolen --tuned <dir> --out <dir> [--eval-feat ..]

Records: `<id>_gateway_flow1s.parquet` rows toward the server (dst_role server), windows k >= 2; the element of a
unit is the host's 5-tuple flow-window (unit score = max, CRITERIA A.4). Inputs: "nolen" = the count, timing, tcp and
rtt groups of capture_features (no length, D16; no population group, B.4); "raw" adds the length group (secondary).
RF-history (EXP12 design): the nolen features at t, t-1, t-2 of the same directional 5-tuple flow (absent = 0) plus
presence flags. Missing statistics (no RTT sample, a single packet) are 0 for every model (LogReg takes no NaN;
rtt_n / iat_n = 0 mark them). Models from common.make_model with the trial's parameters; RF scores on one thread
(common.deterministic). Fit on all training-group records (no subsample, no class weights).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import sealed_guard  # noqa: E402
from common import SEEDS, deterministic, make_model  # noqa: E402

MODELS = {"RF-history": 1, "RF": 2, "XGBoost": 3, "LightGBM": 4, "CatBoost": 5, "LogReg": 6}   # method numbers (draws)


def columns(feat):
    c = pd.read_csv(os.path.join(feat, "columns.csv"))
    nolen = c[c.group.isin(["count", "timing", "tcp", "rtt"])].column.tolist()
    return nolen, nolen + c[c.group == "length"].column.tolist()


KEY = ["a", "b", "proto", "win"]
LAG = ("_l1", "_l2")


def _path(feat, sid):
    return sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet"))


def _count(feat, sid):
    f = pd.read_parquet(_path(feat, sid), columns=["dst_role", "win"])
    return int(((f.dst_role == "server") & (f.win >= 2)).sum())


def _scenario(feat, sid, nolen, xc):
    """Records toward the server (k >= 2) of one scenario, in file order: X (float32, columns xc), src, win, label.
    Memory (2026-11-27 OOM): only the columns xc needs are read, numeric columns go to float32 once at read (the
    previous code cast after the lag merge; counts are exact in float32 and doubles are rounded once either way), and
    the lag columns are built only when xc has them (RF-history). Values and row order equal the previous frame
    (checked on all 1,440 dev scenarios, memory/decisions.md 2026-11-27)."""
    hist = any(c.endswith(LAG) for c in xc)
    own = [c for c in xc if not c.endswith(LAG)]
    need = list(dict.fromkeys(own + (nolen if hist else [])))
    f = pd.read_parquet(_path(feat, sid), columns=["src", "dst_role", "label"] + KEY + [c for c in need if c not in KEY])
    f = f[f.dst_role == "server"].reset_index(drop=True)
    num = f[need].astype(np.float32)
    col = {c: num[c].to_numpy() for c in own}
    if hist:
        base = pd.concat([f[KEY], num[nolen]], axis=1)
        for lag in (1, 2):
            p = base.copy(); p["win"] = p["win"] + lag
            m = f[KEY].merge(p, on=KEY, how="left")
            for c in nolen: col[f"{c}_l{lag}"] = m[c].fillna(0).to_numpy(np.float32)
            col[f"present_l{lag}"] = m[nolen[0]].notna().to_numpy().astype(np.float32)
    keep = (f.win >= 2).to_numpy()
    X = np.empty((int(keep.sum()), len(xc)), np.float32)
    for j, c in enumerate(xc):
        v = col[c][keep]
        X[:, j] = np.where(np.isnan(v), np.float32(0), v)   # RTT / IAT statistics without a sample (rtt_n, iat_n = 0) -> 0
    return X, f.src.to_numpy()[keep], f.win.to_numpy()[keep], f.label.to_numpy()[keep]


class Frame:
    """Records of a scenario list in one preallocated float32 matrix (rows: scenarios in list order, file order
    within). sid = index into ids; src = index into srcs."""

    def __init__(self, feat, ids, xc, jobs, chunk=64):
        nolen, _ = columns(feat)
        self.ids, self.xc = list(ids), list(xc)
        cnt = Parallel(jobs)(delayed(_count)(feat, s) for s in self.ids)
        n = int(sum(cnt))
        self.X = np.empty((n, len(xc)), np.float32)
        self.sid = np.repeat(np.arange(len(self.ids), dtype=np.int32), cnt)
        self.src = np.empty(n, np.int32); self.win = np.empty(n, np.int64); self.label = np.empty(n, np.int64)
        lut, o = {}, 0
        for i in range(0, len(self.ids), chunk):           # chunks: workers hand back one scenario's arrays at a time
            for X, src, win, lab in Parallel(jobs)(delayed(_scenario)(feat, s, nolen, xc) for s in self.ids[i:i + chunk]):
                k = len(X)
                u, inv = np.unique(src.astype(str), return_inverse=True)
                self.X[o:o + k] = X; self.win[o:o + k] = win; self.label[o:o + k] = lab
                self.src[o:o + k] = np.array([lut.setdefault(x, len(lut)) for x in u], np.int32)[inv]
                o += k
        assert o == n, (o, n)
        self.srcs = np.array(sorted(lut, key=lut.get), dtype=object)
        E.free_workers()

    def rows(self, ids):
        return np.isin(self.sid, [self.ids.index(s) for s in ids])

    def keys(self, sel):
        return pd.DataFrame({"scenario_id": np.array(self.ids, dtype=object)[self.sid[sel]],
                             "src": self.srcs[self.src[sel]], "win": self.win[sel]})


_FRAMES = {}


def frame(feat, ids, xc, jobs=4):
    k = (feat, tuple(ids), tuple(xc))
    if k not in _FRAMES:
        _FRAMES.clear()                                     # one frame in memory at a time
        _FRAMES[k] = Frame(feat, ids, xc, jobs)
    return _FRAMES[k]


def xcols(model, inp, feat):
    nolen, raw = columns(feat)
    if model == "RF-history":
        assert inp == "nolen", "RF-history uses the nolen features (CRITERIA B.4)"
        return nolen + [f"{c}_l{l}" for l in (1, 2) for c in nolen] + ["present_l1", "present_l2"]
    return nolen if inp == "nolen" else raw


def build(model, cfg):
    m = make_model("RF" if model == "RF-history" else model)
    if model == "LogReg":
        m.set_params(**{f"logisticregression__{k}": v for k, v in cfg.items()})
    elif cfg:
        m.set_params(**cfg)
    return m


SPACES = {
    # n_estimators <= 150: memory (plan §2.10 note, 2026-11-27)
    "RF": lambda r: {"n_estimators": int(r.choice([50, 100, 150])), "max_depth": [None, 12, 20, 30][r.integers(4)],
                     "min_samples_leaf": int(r.choice([1, 2, 5, 10])), "max_features": ["sqrt", 0.3, 0.5][r.integers(3)]},
    "XGBoost": lambda r: {"n_estimators": int(r.choice([100, 200, 400])), "max_depth": int(r.choice([4, 6, 8, 10])),
                          "learning_rate": float(r.choice([0.03, 0.05, 0.1, 0.2])), "subsample": float(r.choice([0.7, 0.85, 1.0])),
                          "colsample_bytree": float(r.choice([0.7, 0.85, 1.0]))},
    "LightGBM": lambda r: {"n_estimators": int(r.choice([100, 200, 400])), "max_depth": int(r.choice([4, 6, 8, -1])),
                           "num_leaves": int(r.choice([15, 31, 63, 127])), "learning_rate": float(r.choice([0.03, 0.05, 0.1, 0.2])),
                           "colsample_bytree": float(r.choice([0.7, 0.85, 1.0]))},
    "CatBoost": lambda r: {"iterations": int(r.choice([100, 200, 400])), "depth": int(r.choice([4, 6, 8])),
                           "learning_rate": float(r.choice([0.03, 0.05, 0.1, 0.2])), "l2_leaf_reg": float(r.choice([1, 3, 10]))},
    "LogReg": lambda r: {"C": float(r.choice([0.001, 0.01, 0.1, 1, 10, 100])), "class_weight": [None, "balanced"][r.integers(2)]},
}
SPACES["RF-history"] = SPACES["RF"]


class Method:
    """nsb2p_eval method interface for one tabular model and input."""

    def __init__(self, model, inp, units, feat=E.DEV_FEAT, jobs=4):
        self.model, self.inp, self.units, self.feat, self.jobs = model, inp, units, feat, jobs
        self.default, self.space = {}, SPACES[model]
        self.dev_ids = sorted(units.scenario_id.unique())
        self.xc = xcols(model, inp, feat)

    def run(self, cfg, seed, train_part, targets):
        role = N.roles(N.load_splits(), seed)
        D = frame(self.feat, self.dev_ids, self.xc, self.jobs)
        rs = np.array([role.get(N.group_key(s)) == "train" and (train_part != "main" or "_main_" in s) for s in D.ids])
        tr = rs[D.sid]
        Xtr = D.X[tr]
        m = build(self.model, cfg).fit(Xtr, D.label[tr])
        del Xtr
        m = deterministic(m)
        out = {}
        for name, (feat, u) in targets.items():
            ids = sorted(u.scenario_id.unique())
            T = D if feat == self.feat else frame(feat, ids, self.xc, self.jobs)
            sel = T.rows(ids)
            s = np.concatenate([m.predict_proba(T.X[i])[:, 1] for i in np.array_split(np.flatnonzero(sel), max(1, sel.sum() // 500_000))])
            out[name] = E.unit_max(u, T.keys(sel), s)
        return out


def reference(out, units):
    """Default RF-history on the five seeds; r*_seed = validation unit recall at 0.5 (plan §2.10), written to
    <out>/reference_recall.csv; scores cached in <out>/RF-history_nolen/cache, where the RF-history tuning reuses them."""
    os.makedirs(out, exist_ok=True)
    M = Method("RF-history", "nolen", units)
    rows = []
    for seed in SEEDS:
        u = E.role_units(units, seed, "val")
        s, sec = E._cached(M, M.default, seed, "all", u, M.feat, os.path.join(out, "RF-history_nolen"))
        rr = N.rates(s, u.y.to_numpy(), u.cls.to_numpy(), np.nextafter(0.5, 1))   # flagged when p > 0.5 (= predict())
        rows.append({"seed": seed, "r_star": rr["recall"], "fpr_udp_at_0.5": rr["fpr_udp"], "fpr_tcp_at_0.5": rr["fpr_tcp"],
                     "coverage": float(np.isfinite(s).mean()), "fit_score_s": sec})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "reference_recall.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["reference", "tune", "final"])
    ap.add_argument("--model", default="RF-history", choices=list(MODELS)); ap.add_argument("--input", default="nolen", choices=["nolen", "raw"])
    ap.add_argument("--units", default=E.DEV_UNITS); ap.add_argument("--ref", default="", help="folder with reference_recall.csv")
    ap.add_argument("--tuned", default=""); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--out", required=True)
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    if a.cmd == "reference":
        return reference(a.out, units)
    M = Method(a.model, a.input, units, jobs=a.jobs)
    name = f"{a.model}_{a.input}"
    if a.cmd == "tune":
        if name == "RF-history_nolen" and not a.ref and not os.path.exists(os.path.join(a.out, "reference_recall.csv")):
            reference(a.out, units)                         # the reference recall comes first (plan §2.10)
        E.tune(M, name, MODELS[a.model] * 10 + (a.input == "raw"), os.path.join(a.out, name), units, ref_root=a.ref or a.out)
    else:
        cfg = json.load(open(os.path.join(a.tuned, f"{a.model}_nolen", "selection.json")))["config"]   # raw reuses nolen (§2.10)
        E.final(M, name, cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
