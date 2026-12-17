#!/usr/bin/env python3
"""EXP17: online isolation forest (OADSD), reimplemented from Zhang et al. (IEEE TIFS 2023) per the written spec
`experiments/nsb2p/SPEC_entropy_iforest.md` §2 (D34; final-run code). Run with .venv-dl (PyTorch).

    .venv-dl/bin/python analysis/baselines/iforest_zhang.py extract --variant masked|raw --out <dir> [--jobs 6]
    .venv-dl/bin/python analysis/baselines/iforest_zhang.py tune --vec <dir> --ref <reference dir> --out <dir>
    .venv-dl/bin/python analysis/baselines/iforest_zhang.py final --vec <dir> --tuned <dir> --out <dir> --name iForest_raw|iForest_masked

extract: per scenario, the gateway capture's packets toward the server (nsb2p_pcap; sealed guard), per directional
5-tuple flow and 1-s slot k >= 2 in which the flow sends: the flow's most recent L = 900 packets up to the end of slot
k (zero-padded in front), M = 8 per-packet features [IP length, transport payload length, header length, IAT (ms),
direction (0), TCP flags, TCP window, TTL]; masked: the three length fields 0 and non-first fragments dropped (D16);
log1p, average-pooled over 9 packets -> 100 x 8, stored as float16 with (src, win, y).
Method (per split seed and training part): standardisation and a 1D-CNN autoencoder (spec: pooling in front, conv
stem, one pre-activation residual block, strided conv, global average, linear code; mirrored decoder; MSE, Adam 1e-3,
batch 512, 5 epochs) fit on <= 200 flow-windows per training-group scenario (seed 42 draw); isolation forest (own
numpy trees grown until one sample per leaf, T trees on random subsamples of psi codes); weighted path length
h_w = w . Z / T, score 2^(-h_w / c(psi)), lambda = 0.6; optional feedback update (OMD on the hinge loss, eta_t =
G / sqrt(t), G = 1, weights clipped to [-G, G], triggered when a batch's FPR exceeds 10% by >= 5%) streamed over the
training sample with its labels, then frozen. Unit score = max over the host's flow-windows of k.
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import nsb2p_pcap as P  # noqa: E402

L, POOL, M = 900, 9, 8
DEV_SIM = os.path.join(REPO, "results/2026-11-25_EXP15_nsb2p_dev/sim")


# ------------------------------------------------------------------ extraction
def _pkt_features(r, masked):
    l4 = P.l4_present(r)
    tcp, udp = l4 & (r["proto"] == 6), l4 & (r["proto"] == 17)
    hdr = 20 + np.where(tcp, r["tcp_hdr"].astype(np.int64), np.where(udp, 8, 0))     # IPv4 (no options) + transport
    pay = np.maximum(r["ip_len"].astype(np.int64) - hdr, 0)
    X = np.zeros((len(r), M), np.float32)
    if not masked:
        X[:, 0] = r["ip_len"]; X[:, 1] = pay; X[:, 2] = hdr
    X[:, 5] = np.where(r["proto"] == 6, r["tcp_flags"], 0); X[:, 6] = np.where(r["proto"] == 6, r["tcp_win"], 0); X[:, 7] = r["ttl"]
    return X, l4


def extract_scenario(sim, sid, masked):
    cap, win = P.scenario_files(sim, sid, "gateway")
    role, *_ = P.roles(win)
    attackers = np.array(sorted(a for a, r_ in role.items() if r_ == "attacker"), np.uint32)   # integer addresses
    srv = P.ip_int(N.SERVER)
    buf, last_ts = {}, {}
    out_k, out_s, out_x = [], [], []
    pend, k = [], None

    def flush(k, pend):
        if not pend: return
        r = np.concatenate([p[0] for p in pend]); X = np.concatenate([p[1] for p in pend]); key = np.concatenate([p[2] for p in pend])
        order = np.argsort(key, kind="stable"); key, r, X = key[order], r[order], X[order]
        cuts = np.flatnonzero(np.diff(key)) + 1
        for seg in np.split(np.arange(len(key)), cuts):
            f = int(key[seg[0]]); ts = r["ts"][seg]
            prev = last_ts.get(f, ts[0])
            X[seg, 3] = np.diff(np.r_[prev, ts]) * 1e3
            last_ts[f] = ts[-1]
            b = np.concatenate([buf.get(f, np.zeros((0, M), np.float32)), X[seg]])[-L:]
            buf[f] = b
            if k >= 2:
                full = np.zeros((L, M), np.float32); full[L - len(b):] = b
                out_k.append(k); out_s.append(int(r["src"][seg[0]])); out_x.append(np.log1p(np.maximum(full, 0)).reshape(L // POOL, POOL, M).mean(1))

    for r in P.read(cap):
        if masked:
            r = r[r["frag_off"] == 0]
        r = r[r["dst"] == srv]
        if not len(r): continue
        X, l4 = _pkt_features(r, masked)
        sp = np.where(l4, r["sport"], 0).astype(np.int64); dp = np.where(l4, r["dport"], 0).astype(np.int64)
        key = (r["src"].astype(np.int64) << 32) | (sp << 16) | dp
        key = key * 4 + np.where(r["proto"] == 6, 1, np.where(r["proto"] == 17, 2, 3))
        slot = np.floor(r["ts"]).astype(np.int64)
        for s in np.unique(slot):
            m = slot == s
            if k is not None and s != k:
                flush(k, pend); pend = []
            k = int(s); pend.append((r[m], X[m], key[m]))
    flush(k, pend)
    src = np.array(out_s, np.uint32)
    y = np.isin(src, attackers).astype(np.int8)
    return src, np.array(out_k, np.int16), np.array(out_x, np.float16).reshape(-1, L // POOL, M), y


def _extract_write(sim, sid, masked, out):
    dst = os.path.join(out, f"{sid}.npz")
    if os.path.exists(dst): return
    src, win, X, y = extract_scenario(sim, sid, masked)
    np.savez(dst + ".tmp.npz", src=src, win=win, X=X, y=y); os.replace(dst + ".tmp.npz", dst)


# ------------------------------------------------------------------ autoencoder and forest
def _ae(code):
    import torch.nn as nn

    class Res(nn.Module):
        def __init__(s, c):
            super().__init__()
            s.f = nn.Sequential(nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, c, 3, padding=1))

        def forward(s, x): return x + s.f(x)

    class AE(nn.Module):
        def __init__(s):
            super().__init__()
            s.enc = nn.Sequential(nn.Conv1d(M, 32, 5, padding=2), Res(32), nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, code))
            s.dec = nn.Sequential(nn.Linear(code, 64 * 50), nn.Unflatten(1, (64, 50)), nn.ReLU(),
                                  nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), Res(32), nn.Conv1d(32, M, 5, padding=2))

        def forward(s, x): return s.dec(s.enc(x))
    return AE()


def c_psi(n):
    return 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n if n > 2 else 1.0


class Forest:
    def __init__(self, H, T, psi, rng):
        self.feat, self.thr, self.left, self.right = [], [], [], []
        self.roots = []
        for _ in range(T):
            idx = rng.choice(len(H), min(psi, len(H)), replace=False)
            self.roots.append(self._grow(H[idx], rng))
        self.feat, self.thr = np.array(self.feat), np.array(self.thr)
        self.left, self.right = np.array(self.left), np.array(self.right)
        self.internal = self.feat >= 0
        self.T, self.c = T, c_psi(min(psi, len(H)))

    def _grow(self, X, rng):
        i = len(self.feat); self.feat.append(-1); self.thr.append(0.0); self.left.append(-1); self.right.append(-1)
        if len(X) <= 1: return i
        lo, hi = X.min(0), X.max(0); cand = np.flatnonzero(hi > lo)
        if not len(cand): return i
        q = int(rng.choice(cand)); t = float(rng.uniform(lo[q], hi[q]))
        m = X[:, q] <= t
        self.feat[i] = q; self.thr[i] = t
        self.left[i] = self._grow(X[m], rng); self.right[i] = self._grow(X[~m], rng)
        return i

    def paths(self, H, w, want_z=False):
        """Weighted path length per sample (w over all nodes; only internal nodes count); optionally visited nodes."""
        h = np.zeros(len(H)); Z = [] if want_z else None
        for r in self.roots:
            node = np.full(len(H), r)
            while True:
                act = self.internal[node]
                if not act.any(): break
                ii = np.flatnonzero(act); nd = node[ii]
                h[ii] += w[nd]
                if want_z: Z.append((ii, nd))
                go = H[ii, self.feat[nd]] <= self.thr[nd]
                node[ii] = np.where(go, self.left[nd], self.right[nd])
        return h / self.T, Z


# ------------------------------------------------------------------ method
class Method:
    def __init__(self, units, vec, threads=8):
        import torch
        torch.set_num_threads(threads)
        self.units, self.vec = units, vec
        self.default = {"T": 100, "psi": 256, "code": 16, "delta": 2.0, "update": True}
        self.space = lambda r: {"T": int(r.choice([50, 100, 200])), "psi": int(r.choice([64, 256, 1024])), "code": int(r.choice([8, 16, 32])),
                                "delta": float(r.choice([1.0, 2.0, 4.0])), "update": bool(r.integers(2))}
        self.dev = sorted(units.scenario_id.unique())
        self._ae_cache = {}

    def _load(self, sid):
        z = np.load(os.path.join(self.vec, f"{sid}.npz"))
        return z["src"], z["win"], z["X"], z["y"]

    def _sample(self, ids):
        rng = np.random.default_rng(42); X, y = [], []
        for s in ids:
            _, _, x, yy = self._load(s)
            i = rng.choice(len(x), min(200, len(x)), replace=False) if len(x) else []
            X.append(x[i].astype(np.float32)); y.append(yy[i])
        return np.concatenate(X), np.concatenate(y)

    def _encoder(self, seed, tp, code, Xtr):
        import torch
        k = (seed, tp, code)
        if k not in self._ae_cache:
            torch.manual_seed(42)
            mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6
            net = _ae(code); opt = torch.optim.Adam(net.parameters(), 1e-3)
            T = torch.from_numpy(((Xtr - mu) / sd).transpose(0, 2, 1).copy())
            g = torch.Generator().manual_seed(42)
            for ep in range(5):
                net.train()
                for b in torch.randperm(len(T), generator=g).split(512):
                    loss = ((net(T[b]) - T[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); self._ae_cache[k] = (net, mu, sd)
        return self._ae_cache[k]

    def _encode(self, enc, X):
        import torch
        net, mu, sd = enc
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                t = torch.from_numpy(((X[i:i + 8192].astype(np.float32) - mu) / sd).transpose(0, 2, 1).copy())
                out.append(net.enc(t).numpy())
        return np.concatenate(out) if out else np.zeros((0, net.enc[-1].out_features), np.float32)

    def run(self, cfg, seed, train_part, targets):
        role = N.roles(N.load_splits(), seed)
        tr = [s for s in self.dev if role[N.group_key(s)] == "train" and (train_part != "main" or "_main_" in s)]
        Xtr, ytr = self._sample(tr)
        enc = self._encoder(seed, train_part, cfg["code"], Xtr)
        Htr = self._encode(enc, Xtr)
        rng = np.random.default_rng(42)
        F = Forest(Htr, cfg["T"], cfg["psi"], rng)
        w = np.ones(len(F.feat))
        lam = 0.6; h_thr = -F.c * math.log2(lam)                   # s > lambda  <=>  h_w < h_thr
        if cfg["update"]:
            G, t = 1.0, 0
            order = rng.permutation(len(Htr))
            for b in np.array_split(order, max(len(order) // 1000, 1)):
                h, Z = F.paths(Htr[b], w, want_z=True)
                pred_att = h < h_thr; yb = ytr[b]
                fpr = pred_att[yb == 0].mean() if (yb == 0).any() else 0.0
                if fpr - 0.10 < 0.05: continue
                wrong = pred_att != (yb == 1)
                yhat = np.where(yb == 1, -1.0, 1.0)                  # paper: -1 malicious, +1 benign
                for ii, nd in Z:
                    sel = wrong[ii]
                    if not sel.any(): continue
                    t += int(sel.sum())
                    eta = G / math.sqrt(max(t, 1))
                    np.add.at(w, nd[sel], (eta / cfg["delta"]) * yhat[ii[sel]] / F.T)
                np.clip(w, -G, G, out=w)
        out = {}
        for name, (feat, u) in targets.items():
            el = []
            for s in sorted(u.scenario_id.unique()):
                src, win, X, _ = self._load(s)
                if not len(X): continue
                h, _ = F.paths(self._encode(enc, X), w)
                el.append(pd.DataFrame({"scenario_id": s, "src": [P.ip_str(x) for x in src], "win": win, "score": 2.0 ** (-h / F.c)}))
            el = pd.concat(el, ignore_index=True)
            out[name] = E.unit_max(u, el[["scenario_id", "src", "win"]], el.score.to_numpy())
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "tune", "final"]); ap.add_argument("--variant", default="masked")
    ap.add_argument("--vec", default=""); ap.add_argument("--units", default=E.DEV_UNITS); ap.add_argument("--ref", default="")
    ap.add_argument("--tuned", default=""); ap.add_argument("--name", default="iForest_masked"); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--ids", default=os.path.join(REPO, "experiments/nsb2p/ids_dev.txt")); ap.add_argument("--out", required=True)
    ap.add_argument("--sim", default=DEV_SIM, help="extract: simulation folder (EXP19: sealed)")
    E.add_eval_args(ap)
    a = ap.parse_args()
    if a.cmd == "extract":
        d = os.path.join(a.out, "vec"); os.makedirs(d, exist_ok=True)
        ids = [l.strip() for l in open(a.ids) if l.strip()]
        Parallel(a.jobs)(delayed(_extract_write)(a.sim, s, a.variant == "masked", d) for s in ids)
        return
    units = E.load_units(a.units)
    M_ = Method(units, a.vec)
    if a.cmd == "tune":
        E.tune(M_, a.name, 12, os.path.join(a.out, a.name), units, ref_root=a.ref)
    else:
        cfg = json.load(open(os.path.join(a.tuned, "iForest_masked", "selection.json")))["config"]
        E.final(M_, a.name, cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
