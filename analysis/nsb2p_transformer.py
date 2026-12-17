#!/usr/bin/env python3
"""EXP17 Transformer comparator on NSB-2P (plan §2.5, §2.10; CRITERIA B.4; final-run code). Run with .venv-dl.

    .venv-dl/bin/python analysis/nsb2p_transformer.py tune --ref <reference dir> --out <dir>
    .venv-dl/bin/python analysis/nsb2p_transformer.py final --tuned <dir> --out <dir>

EXP12 design (analysis/transformer.py, unchanged and imported): causal Transformer encoder over a flow's window
sequence, one prediction per window from the windows seen so far, class-weighted cross-entropy, Adam, early
stopping (patience 3, at most 30 epochs) on the loss of the **validation groups' flows** (CRITERIA B.2; EXP12 used
a split of the training configurations). Flow = directional 5-tuple toward the server (capture-point 1-s flow
windows, all windows of the capture); position = window index minus the flow's first window (as EXP12); features =
the nolen columns of nsb2p_tabular (count, timing, tcp, rtt; no length, D16), log1p (all are non-negative; missing
statistics 0), standardised with training statistics. The loss and the scores use the positions of windows k >= 2
(the units' windows); earlier windows are inputs only. Unit score = max over the host's flow-windows of k of
P(attack).
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import nsb2p_tabular as T  # noqa: E402
import sealed_guard  # noqa: E402
from transformer import CausalTransformer  # noqa: E402

L_MAX = 15


def _scenario(feat, sid, cols):
    f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet")),
                        columns=["a", "b", "proto", "win", "src", "dst_role", "label"] + cols)
    f = f[f.dst_role == "server"].sort_values(["a", "b", "proto", "win"], kind="stable")
    fid = f.groupby(["a", "b", "proto"], sort=False).ngroup().to_numpy()
    pos = (f.win - f.groupby(["a", "b", "proto"], sort=False).win.transform("min")).to_numpy()
    X = np.log1p(np.maximum(np.nan_to_num(f[cols].to_numpy(np.float64)), 0)).astype(np.float32)
    return {"sid": sid, "fid": fid, "pos": pos, "X": X, "y": f.label.to_numpy(np.int64), "win": f.win.to_numpy(),
            "src": f.src.to_numpy()}


class Seqs:
    """Padded flow sequences of a scenario list: X [n, L, F], mask, y, unit-eligible positions (win >= 2)."""

    def __init__(self, parts):
        n = sum(p["fid"].max() + 1 for p in parts if len(p["fid"]))
        F = parts[0]["X"].shape[1]
        self.X = np.zeros((n, L_MAX, F), np.float32); self.mask = np.zeros((n, L_MAX), bool)
        self.y = np.zeros((n, L_MAX), np.int64); self.elig = np.zeros((n, L_MAX), bool)
        self.win = np.zeros((n, L_MAX), np.int16); self.src = np.empty(n, object); self.sid = np.empty(n, object)
        o = 0
        for p in parts:
            if not len(p["fid"]): continue
            i = p["fid"] + o; j = p["pos"]
            self.X[i, j] = p["X"]; self.mask[i, j] = True; self.y[i, j] = p["y"]; self.elig[i, j] = p["win"] >= 2
            self.win[i, j] = p["win"]; self.src[i] = p["src"]; self.sid[i] = p["sid"]
            o += p["fid"].max() + 1
        self.group = pd.Series(self.sid).map(N.group_key).to_numpy()


_CACHE = {}


def seqs(feat, ids, jobs=8):
    # Key = the whole id list (D37, 2026-12-05). The EXP19 key (feat, len(ids), ids[0]) collided for split seeds 456 and
    # 789 on sealed (288 scenarios each, same first id), so seed 789 was scored on seed 456's sequences.
    k = (feat, tuple(ids))
    if k not in _CACHE:
        cols = T.columns(feat)[0]
        _CACHE[k] = Seqs(Parallel(jobs)(delayed(_scenario)(feat, s, cols) for s in ids))
        E.free_workers()
    return _CACHE[k]


def _batches(idx, bs, rng=None):
    idx = rng.permutation(idx) if rng is not None else idx
    for i in range(0, len(idx), bs): yield idx[i:i + bs]


class Method:
    def __init__(self, units, feat=E.DEV_FEAT, jobs=8, threads=8, epochs=30, patience=3):
        self.units, self.feat, self.jobs, self.epochs, self.patience = units, feat, jobs, epochs, patience
        torch.set_num_threads(threads)
        self.default = {"d": 64, "layers": 1, "heads": 2, "dropout": 0.1, "lr": 1e-3, "batch": 256}
        self.space = lambda r: {"d": int(r.choice([32, 64, 128])), "layers": int(r.choice([1, 2])), "heads": int(r.choice([2, 4])),
                                "dropout": float(r.choice([0.0, 0.1, 0.2])), "lr": float(r.choice([3e-4, 1e-3, 3e-3])),
                                "batch": int(r.choice([128, 256, 512]))}
        self.dev_ids = sorted(units.scenario_id.unique())
        self.log = []

    def _t(self, S, b):
        x = torch.from_numpy((S.X[b] - self.mu) / self.sd); m = torch.from_numpy(S.mask[b]); x[~m] = 0.0
        return x, m, torch.from_numpy(S.y[b]), torch.from_numpy(S.elig[b] & S.mask[b])

    def _loss(self, model, S, idx, loss_fn):
        model.eval(); tot = n = 0.0
        with torch.no_grad():
            for b in _batches(idx, 2048):
                x, m, y, e = self._t(S, b)
                if e.sum() == 0: continue
                tot += loss_fn(model(x, m)[e], y[e]).item() * e.sum().item(); n += e.sum().item()
        return tot / max(n, 1)

    def run(self, cfg, seed, train_part, targets):
        S = seqs(self.feat, self.dev_ids, self.jobs)
        role = pd.Series(S.group).map(N.roles(N.load_splits(), seed)).to_numpy()
        main = np.array(["_main_" in s for s in S.sid])
        tr = np.flatnonzero((role == "train") & (main if train_part == "main" else True))
        va = np.flatnonzero((role == "val") & (main if train_part == "main" else True))
        v = S.X[tr][S.mask[tr]]
        self.mu, self.sd = v.mean(0), v.std(0); self.sd[self.sd == 0] = 1.0
        torch.manual_seed(42); rng = np.random.default_rng(42)
        model = CausalTransformer(S.X.shape[2], L_MAX, d_model=cfg["d"], heads=cfg["heads"], ff=4 * cfg["d"],
                                  layers=cfg["layers"], dropout=cfg["dropout"])
        yv = S.y[tr][S.elig[tr] & S.mask[tr]]
        w = torch.tensor([len(yv) / (2 * max((yv == 0).sum(), 1)), len(yv) / (2 * max((yv == 1).sum(), 1))], dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=w); opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        best, state, bad = math.inf, None, 0
        for ep in range(self.epochs):
            model.train(); t0 = time.time()
            for b in _batches(tr, cfg["batch"], rng):
                x, m, y, e = self._t(S, b)
                if e.sum() == 0: continue
                loss = loss_fn(model(x, m)[e], y[e]); opt.zero_grad(); loss.backward(); opt.step()
            vl = self._loss(model, S, va, loss_fn)
            self.log.append({"seed": seed, "train_part": train_part, "cfg": json.dumps(cfg), "epoch": ep, "val_loss": vl, "s": time.time() - t0})
            print(f"  seed {seed} {train_part} epoch {ep} val {vl:.4f} {time.time() - t0:.0f}s", flush=True)
            if vl < best - 1e-5: best, bad, state = vl, 0, {k: t.clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience: break
        model.load_state_dict(state); model.eval()
        out = {}
        for name, (feat, u) in targets.items():
            ids = sorted(u.scenario_id.unique())
            St = S if feat == self.feat else seqs(feat, ids, self.jobs)
            sel = np.flatnonzero(np.isin(St.sid, ids))
            keys, sc = [], []
            with torch.no_grad():
                for b in _batches(sel, 2048):
                    x, m, _, e = self._t(St, b)
                    p = torch.softmax(model(x, m), -1)[..., 1].numpy()
                    ee = e.numpy()
                    ii, jj = np.nonzero(ee)
                    keys.append(pd.DataFrame({"scenario_id": St.sid[b][ii], "src": St.src[b][ii], "win": St.win[b][ii, jj]}))
                    sc.append(p[ii, jj])
            out[name] = E.unit_max(u, pd.concat(keys, ignore_index=True), np.concatenate(sc))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default=""); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    M = Method(units, threads=a.threads)
    try:
        if a.cmd == "tune":
            E.tune(M, "Transformer", 7, os.path.join(a.out, "Transformer"), units, ref_root=a.ref)
        else:
            cfg = json.load(open(os.path.join(a.tuned, "Transformer", "selection.json")))["config"]
            E.final(M, "Transformer", cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))
    finally:
        os.makedirs(a.out, exist_ok=True)
        pd.DataFrame(M.log).to_csv(os.path.join(a.out, f"train_log_{a.cmd}.csv"), index=False)


if __name__ == "__main__":
    main()
