#!/usr/bin/env python3
"""EXP17: entropy-based detector with dynamic threshold, reimplemented from Tsobdjou, Pierre, Quintero (IEEE TNSM 2022)
per the written spec `experiments/nsb2p/SPEC_entropy_iforest.md` §1 (D34; final-run code).

    python3 analysis/baselines/entropy_tsobdjou.py tune --ref <reference dir> --out <dir>
    python3 analysis/baselines/entropy_tsobdjou.py final --tuned <dir> --out <dir>

Per scenario, online over windows of dT (a multiple of the 100-ms counters `*_gateway_bins100.parquet`; every IP
datagram at the gateway, both directions, summed over ports): normalised source-IP entropy E (Eq. 2; E = 0 when there
is at most one source); connection = unordered IP pair, P = packets of the pair in the window (Alg. 1); suspicious if
E < delta; attack connection if suspicious and P > S (Alg. 2-3); after a non-suspicious window the last-N vectors of E
and of the mean packets per connection are updated and delta = M - k sigma, S = R + j d (Alg. 5); initialised from the
windows in [0, 2.0) s, N = 2.0 / dT (assumption A2, label-free as D15). Score of connection c in window w:
min((delta - E) / sigma, (P - S) / d) with the thresholds in force during w (the paper's decision = score > 0).
Unit score = max over the windows inside the unit's 1-s window of the score of the connection {host, server}.
Unsupervised: nothing is fit; (dT, k, j) are searched on the validation groups (plan §2.10).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import sealed_guard  # noqa: E402

T_INIT = 2.0


def scenario(feat, sid, dT, k, j):
    b = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_bins100.parquet")), columns=["bin", "src", "dst", "pkts"])
    m = int(round(dT / 0.1))
    b["w"] = b.bin // m
    lo = np.minimum(b.src.to_numpy(), b.dst.to_numpy()); hi = np.maximum(b.src.to_numpy(), b.dst.to_numpy())
    b["c0"], b["c1"] = lo, hi
    srcp = b.groupby(["w", "src"]).pkts.sum()
    conn = b.groupby(["w", "c0", "c1"]).pkts.sum()
    n_init = int(round(T_INIT / dT))
    EV, PV, rows = [], [], []
    for w in range(int(b.w.max()) + 1):
        if w not in srcp.index.get_level_values(0): continue
        p = srcp.loc[w].to_numpy(float); p = p / p.sum()
        Ew = float(-(p * np.log2(p)).sum() / np.log2(len(p))) if len(p) > 1 else 0.0
        cw = conn.loc[w]; PC = float(cw.mean())
        if w < n_init:
            EV.append(Ew); PV.append(PC); continue
        if not EV: continue                                  # no traffic in the start-up period: no profile
        M_, sg, R_, d_ = np.mean(EV), np.std(EV), np.mean(PV), np.std(PV)
        delta, S = M_ - k * sg, R_ + j * d_
        a = (delta - Ew) / max(sg, 1e-9)
        sc = np.minimum(a, (cw.to_numpy(float) - S) / max(d_, 1e-9))
        rows.append(pd.DataFrame({"w": w, "c0": cw.index.get_level_values(0), "c1": cw.index.get_level_values(1), "score": sc}))
        if not Ew < delta:                                   # Alg. 5: update only after a non-suspicious window
            EV = (EV + [Ew])[-len(EV):] if len(EV) >= n_init else EV + [Ew]
            PV = (PV + [PC])[-len(PV):] if len(PV) >= n_init else PV + [PC]
    s = pd.concat(rows, ignore_index=True)
    s = s[(s.c0 == N.SERVER) | (s.c1 == N.SERVER)]
    s["src"] = np.where(s.c0 == N.SERVER, s.c1, s.c0)
    s["win"] = (s.w * m) // 10
    out = s.groupby(["src", "win"]).score.max().reset_index()
    out.insert(0, "scenario_id", sid)
    return out


class Method:
    def __init__(self, units, feat=E.DEV_FEAT, jobs=8):
        self.units, self.feat, self.jobs = units, feat, jobs
        self.default = {"dT": 0.1, "k": 12, "j": 5}
        self.space = lambda r: {"dT": float(r.choice([0.1, 0.2])), "k": int(r.integers(1, 17)), "j": int(r.integers(1, 14))}

    def run(self, cfg, seed, train_part, targets):
        out = {}
        for name, (feat, u) in targets.items():
            ids = sorted(u.scenario_id.unique())
            el = pd.concat(Parallel(self.jobs)(delayed(scenario)(feat, s, cfg["dT"], cfg["k"], cfg["j"]) for s in ids), ignore_index=True)
            E.free_workers()
            out[name] = E.unit_max(u, el[["scenario_id", "src", "win"]], el.score.to_numpy())
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default=""); ap.add_argument("--out", required=True)
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    M = Method(units)
    if a.cmd == "tune":
        E.tune(M, "Entropy", 8, os.path.join(a.out, "Entropy"), units, ref_root=a.ref)
    else:
        cfg = json.load(open(os.path.join(a.tuned, "Entropy", "selection.json")))["config"]
        E.final(M, "Entropy", cfg, a.out, E.eval_targets(a, units),
                train_parts=("all",), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
