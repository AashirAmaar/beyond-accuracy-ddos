#!/usr/bin/env python3
"""EXP16: CARD and the count-only detector on NSB-2P (plan §2.4, §2.10; CRITERIA B.4, D24, D25, D28, D33; final-run code).

    python3 analysis/card_train.py extract --out <dir> [--mode packets|bytes]       # training subsample + stage-1 rows
    python3 analysis/card_train.py tune --method card|count --ref <reference dir> --out <dir>
    python3 analysis/card_train.py final --method card|count|count_frozen|card_nopop --tuned <dir> --ref .. --out <dir>

Training rows (extract): every dev scenario's CARD rows (card_rows.rows; packets mode; flat thresholds 1, 0.5, 2, 5),
at most 1,000 flow-bins per class (attack, benign TCP, benign UDP) per scenario, drawn with numpy
default_rng([42, crc32(id)]) -> sub_<mode>.parquet; stage-1 rows (card_rows.win_rows, every bin >= 20 with a flow
toward the server) -> win_<mode>.parquet. A split seed's training set = the rows of its training groups (and only
the main part for criterion 2). Validation and evaluation scenarios are scored completely (all flow-bins), features
recomputed on the fly.
Designs (plan §2.4): C1 stage-1 HistGB on the 19 window columns x stage-2 HistGB on the 165 flow columns, score =
P(attack window) x ECDF of the stage-2 score among the training rows' stage-2 scores; C2 stage 2 alone; C3 one
HistGB on flow + window columns; C4 = C1 with ROCKET (rocket.Rocket, 500 kernels, ridge CV; training
rows capped at 100,000 (plan: 500,000; memory, 2026-11-27), seed 42) on the sequence channels as stage 2. "nopop" (D28/D33 ablation) drops
active_flows, new_flows_2s, departed_flows_2s from the window columns. Unit score = max over the host's flow-bins of
the window (CRITERIA A.4). Count-only (B.4, D24): HistGB on the 20 per-bin packet counts of the flow (channel c1 =
log1p of the counts; trees are invariant to this monotone map), default settings for the frozen comparator.
"""
import argparse, json, os, sys, zlib
import numpy as np
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_rows as CR  # noqa: E402
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

FLATS = (1.0, 0.5, 2.0, 5.0)
PER_CLASS = 1000
ROCKET_MAX_TRAIN = 100_000   # was 500,000 (plan §2.4); lowered for memory before any trial result (2026-11-27 OOM, plan §2.10 note)
HGB = lambda r: {"learning_rate": float(r.choice([0.03, 0.05, 0.1, 0.2])), "max_iter": int(r.choice([100, 200, 400])),
                 "max_leaf_nodes": int(r.choice([15, 31, 63, 127])), "min_samples_leaf": int(r.choice([20, 100, 500])),
                 "l2_regularization": float(r.choice([0.0, 0.1, 1.0]))}


def hgb(params):
    return HistGradientBoostingClassifier(random_state=42, **params)


# ------------------------------------------------------------------ extraction
def _extract_one(feat, sid, mode):
    r = CR.rows(feat, sid, mode, flats=FLATS if mode == "packets" else (None,))
    w = CR.win_rows(r)
    rng = np.random.default_rng([42, zlib.crc32(sid.encode())])
    parts = [g.iloc[np.sort(rng.choice(len(g), min(PER_CLASS, len(g)), replace=False))] for _, g in r.groupby("cls", sort=True)]
    return pd.concat(parts, ignore_index=True), w


def extract(out, units, feat, mode, jobs):
    ids = sorted(units.scenario_id.unique())
    ws, wsub = None, None
    for i in range(0, len(ids), 64):
        res = Parallel(jobs)(delayed(_extract_one)(feat, s, mode) for s in ids[i:i + 64])
        sub = pa.Table.from_pandas(pd.concat([a for a, _ in res], ignore_index=True), preserve_index=False)
        win = pa.Table.from_pandas(pd.concat([b for _, b in res], ignore_index=True), preserve_index=False)
        wsub = wsub or pq.ParquetWriter(os.path.join(out, f"sub_{mode}.parquet"), sub.schema)
        ws = ws or pq.ParquetWriter(os.path.join(out, f"win_{mode}.parquet"), win.schema)
        wsub.write_table(sub); ws.write_table(win)
        print(f"extract {mode}: {min(i + 64, len(ids))}/{len(ids)}", flush=True)
    wsub.close(); ws.close()


# ------------------------------------------------------------------ scoring of whole scenarios (workers)
def _apply(bundle, r):
    """Flow-bin scores of one scenario's rows r for a fitted bundle."""
    d = bundle["design"]
    if d == "count":
        return bundle["m2"].predict_proba(r[bundle["cols2"]].to_numpy(np.float32))[:, 1]
    if d in ("C2", "C3"):
        return bundle["m2"].predict_proba(r[bundle["cols2"]].to_numpy(np.float32))[:, 1]
    p1 = bundle["m1"].predict_proba(r[bundle["cols1"]].to_numpy(np.float32))[:, 1]
    if d == "C1":
        s2 = bundle["m2"].predict_proba(r[bundle["cols2"]].to_numpy(np.float32))[:, 1]
    else:                                                     # C4: ROCKET stage 2
        s2 = bundle["m2"].score(_rocket_df(r, bundle["cols2"]))
    ref = bundle["ecdf"]
    return p1 * np.searchsorted(ref, s2, side="right") / len(ref)


def _rocket_df(r, cols):
    """Rocket reads seq_c{c}_t{t} with contiguous channel numbers: renumber c1, c3..c9 -> c0..c7."""
    ch = sorted({c.split("_")[1] for c in cols}, key=lambda c: int(c[1:]))
    ren = {c: f"seq_c{ch.index(c.split('_')[1])}_{c.split('_')[2]}" for c in cols}
    return r[cols].rename(columns=ren)


def _score_one(feat, sid, mode, flat, bundles):
    r = CR.rows(feat, sid, mode, flats=(flat,))
    keys = r[["scenario_id", "src", "win"]]
    out = {}
    for name, b in bundles.items():
        s = _apply(b, r)
        out[name] = keys.assign(score=s).groupby(["scenario_id", "src", "win"], sort=False).score.max().reset_index()
    return out


# ------------------------------------------------------------------ the method
class Card:
    """nsb2p_eval interface. method "card": CARD designs; "count": count-only detector."""
    method_no = {"card": 101, "count": 102}

    def __init__(self, method, units, sub_dir, feat=E.DEV_FEAT, mode="packets", jobs=8, nopop=False):
        self.method, self.units, self.feat, self.mode, self.jobs, self.nopop = method, units, feat, mode, jobs, nopop
        self.sub_dir = sub_dir
        self._sub = self._win = None
        if method == "card":
            self.default = {"design": "C1", "flat": 1.0, "hgb": {}}
            sp = lambda r: {"design": ["C1", "C2", "C3"][r.integers(3)], "flat": float(r.choice(FLATS)), "hgb": HGB(r)}
            sp.fixed = True
            self.space = lambda r: sp(r) if r is not None else (
                [{"design": d, "flat": 1.0, "hgb": {}} for d in ("C2", "C3", "C4")] +
                [{"design": "C1", "flat": f, "hgb": {}} for f in (0.5, 2.0, 5.0)])
            self.space.fixed = True
        else:
            self.default = {"design": "count", "hgb": {}}
            self.space = lambda r: {"design": "count", "hgb": HGB(r)}

    # Memory (2026-11-27 OOM): the flow-bin subsample (3.3 M rows x 190 float32 columns) is no longer held in memory.
    # Each fit reads only its training rows and the columns it needs, row group by row group, into one array; for
    # HistGradientBoosting directly as float64, the dtype it converts every input to (sklearn X_DTYPE), so the values
    # it sees are unchanged. Fitted models checked equal to the previous code (memory/decisions.md 2026-11-27).
    def _sub_path(self):
        return os.path.join(self.sub_dir, f"sub_{self.mode}.parquet")

    def data(self):
        """Stage-1 rows (small, in memory) and the subsample's column names."""
        if self._win is None:
            self._win = pd.read_parquet(os.path.join(self.sub_dir, f"win_{self.mode}.parquet"))
            self._win["g"] = self._win.scenario_id.map(N.group_key)
            for c in ("scenario_id", "src", "cls", "g"):
                if c in self._win: self._win[c] = self._win[c].astype("category")
            self._names = pq.ParquetFile(self._sub_path()).schema_arrow.names
        return self._names, self._win

    def _train_rows(self, role, train_part):
        """Training rows of the subsample (bool, file row order)."""
        sid = pq.read_table(self._sub_path(), columns=["scenario_id"], read_dictionary=["scenario_id"]).column("scenario_id").combine_chunks()
        cats = sid.dictionary.to_pylist()
        ok = np.array([role.get(N.group_key(s)) == "train" and (train_part != "main" or "_main_" in s) for s in cats])
        return ok[sid.indices.to_numpy()]

    def _sub_matrix(self, rows, cols, dtype, out=None):
        """Rows `rows` (bool) of the subsample's columns `cols` as one C-ordered array of dtype (or filled into out)."""
        pf = pq.ParquetFile(self._sub_path())
        X = np.empty((int(rows.sum()), len(cols)), dtype) if out is None else out
        i = o = 0
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=list(dict.fromkeys(cols)))
            m = rows[i:i + t.num_rows]; k = int(m.sum())
            if k:
                for j, c in enumerate(cols):
                    X[o:o + k, j] = t.column(c).to_numpy()[m]
            i += t.num_rows; o += k; del t
        assert i == len(rows) and o == len(X)
        return X

    def _f64(self, rows, cols):
        """HistGradientBoosting's training matrix: float64 (its working dtype), file-backed (np.memmap under results/dev,
        unlinked at once). Its pages are page cache the kernel can drop, so only HGB's own copies (the early-stopping
        split) count as process memory; the values are the same."""
        d = os.path.join(N.REPO, "results", "dev", "card_mmap"); os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"X_{os.getpid()}_{id(rows)}.npy")
        X = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(int(rows.sum()), len(cols)))
        os.remove(path)
        self._sub_matrix(rows, cols, np.float64, out=X); X.flush()
        return X

    def cols(self, cfg):
        names, _ = self.data()
        flow, win = CR.feature_cols(pd.DataFrame(columns=[c for c in names if not ("_f" in c and c.startswith(("beta_", "gamma_")))]), self.mode)
        if self.nopop: win = [c for c in win if c[2:] not in CR.POP]
        return flow, win

    def fit(self, cfg, seed, train_part):
        _, win = self.data()
        role = N.roles(N.load_splits(), seed)
        tr = self._train_rows(role, train_part); trw = (win.g.map(role) == "train").to_numpy()
        if train_part == "main":
            trw &= win.scenario_id.str.contains("_main_").to_numpy()
        y = self._sub_matrix(tr, ["y"], np.int8)[:, 0]
        d = cfg["design"]
        if d == "count":
            c2 = [f"seq_c1_t{j}" for j in range(20)]
            return {"design": d, "cols2": c2, "m2": hgb(cfg["hgb"]).fit(self._f64(tr, c2), y)}
        flow, wc = self.cols(cfg)
        f = cfg.get("flat", 1.0)
        src = [f"{c}_f{f:g}" if c in ("beta", "gamma") and f != 1.0 else c for c in flow]   # beta / gamma at the trial's flat
        b = {"design": d, "flat": f}
        if d in ("C1", "C4"):
            b["cols1"] = wc
            b["m1"] = hgb(cfg["hgb"]).fit(win.loc[trw, wc].to_numpy(np.float32), win.yb.to_numpy()[trw])
        if d in ("C1", "C2"):
            X = self._f64(tr, src)
            b["cols2"] = flow; b["m2"] = hgb(cfg["hgb"]).fit(X, y)
        elif d == "C3":
            b["cols2"] = flow + wc
            b["m2"] = hgb(cfg["hgb"]).fit(self._f64(tr, src + wc), y)
        elif d == "C4":
            from rocket import Rocket                            # analysis/rocket.py
            seq = [c for c in flow if c.startswith("seq_")]
            b["cols2"] = seq
            X = pd.DataFrame(self._sub_matrix(tr, seq, np.float32), columns=seq)
            ix = np.arange(tr.sum())
            if len(ix) > ROCKET_MAX_TRAIN:
                ix = np.sort(np.random.default_rng(42).choice(len(ix), ROCKET_MAX_TRAIN, replace=False))
            schema = type("S", (), {"features": []})()
            b["m2"] = Rocket(schema, seed=42, n_kernels=500).fit(_rocket_df(X.iloc[ix], seq).reset_index(drop=True), y[ix])
        if d in ("C1", "C4"):                                 # ECDF reference: stage-2 scores of the training rows
            s2 = b["m2"].predict_proba(X)[:, 1] if d == "C1" else \
                np.concatenate([b["m2"].score(_rocket_df(X.iloc[i:i + 200_000], seq).reset_index(drop=True)) for i in range(0, len(X), 200_000)])
            b["ecdf"] = np.sort(s2)
        return b

    def run(self, cfg, seed, train_part, targets):
        b = self.fit(cfg, seed, train_part)
        flat = None if cfg.get("flat", 1.0) == 1.0 else cfg["flat"]
        return self.score({"m": b}, flat, targets)["m"]

    def score(self, bundles, flat, targets):
        out = {k: {} for k in bundles}
        for name, (feat, u) in targets.items():
            ids = sorted(u.scenario_id.unique())
            res = Parallel(self.jobs)(delayed(_score_one)(feat, s, self.mode, flat, bundles) for s in ids)
            E.free_workers()
            for k in bundles:
                out[k][name] = E.unit_max(u, pd.concat([r[k] for r in res], ignore_index=True)[["scenario_id", "src", "win"]],
                                          pd.concat([r[k] for r in res], ignore_index=True).score.to_numpy())
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "tune", "final"])
    ap.add_argument("--method", default="card", choices=["card", "count", "count_frozen", "card_nopop"])
    ap.add_argument("--mode", default="packets", choices=["packets", "bytes"]); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--sub", default="", help="folder with sub_<mode>.parquet / win_<mode>.parquet (default: --out)")
    ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default=""); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    E.add_eval_args(ap)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    units = E.load_units(a.units)
    if a.cmd == "extract":
        return extract(a.out, units, E.DEV_FEAT, a.mode, a.jobs)
    base = {"card": "card", "card_nopop": "card", "count": "count", "count_frozen": "count"}[a.method]
    M = Card(base, units, a.sub or a.out, mode=a.mode, jobs=a.jobs, nopop=a.method == "card_nopop")
    name = a.method + ("" if a.mode == "packets" else f"_{a.mode}")
    if a.cmd == "tune":
        E.tune(M, name, Card.method_no[base], os.path.join(a.out, name), units, ref_root=a.ref)
    else:
        if a.method == "count_frozen":
            cfg = M.default                                     # CRITERIA B.4: default settings
        else:
            cfg = json.load(open(os.path.join(a.tuned, "card" if base == "card" else "count", "selection.json")))["config"]
        if a.mode == "bytes":                                    # D19: the chosen design in bytes mode, bytes' own flat
            cfg = dict(cfg, flat=1.0)
        E.final(M, name, cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
