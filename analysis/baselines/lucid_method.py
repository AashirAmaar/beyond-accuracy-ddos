#!/usr/bin/env python3
"""EXP17: LUCID under the common protocol (plan §2.5, §2.10; final-run code; analysis environment).

    python3 analysis/baselines/lucid_method.py tune --frag <dir> --ref <reference dir> --out <dir>
    python3 analysis/baselines/lucid_method.py final --frag <dir> --tuned <dir> --out <dir> [--name LUCID_raw]

Each fit runs analysis/baselines/lucid_run.py in LUCID's environment on the fragments (lucid_adapter.py extract,
time window 1 s, 10 packets; raw or --masked input, D16) of the training groups' dev scenarios, with early stopping
on the validation groups' fragments, and scores the target scenarios. Unit score (CRITERIA A.4) = max over the
fragments between the host and the server with a packet in window k (first_ts .. last_ts); a fragment spans at most
two 1-s windows. Search (plan §2.10): trial 0 = Conv2DModel defaults (lr 0.01, 64 kernels, no regularization, no
dropout), batch 1024; then draws from LUCID's own grid. The configuration is searched on the masked input and reused
for raw (plan §2.10 note).
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

PY = os.path.join(REPO, "external/lucid/.venv/bin/python")
GRID = {"learning_rate": [0.1, 0.01], "batch_size": [1024, 2048], "kernels": [32, 64], "regularization": [None, "l1"],
        "dropout": [None, 0.2]}


def elements(npz):
    z = np.load(npz, allow_pickle=False)
    src, dst = z["src"].astype(str), z["dst"].astype(str)
    host = np.where(src == N.SERVER, dst, src)
    ok = (src == N.SERVER) | (dst == N.SERVER)
    k0, k1 = np.floor(z["first_ts"]).astype(int), np.floor(z["last_ts"]).astype(int)
    d = pd.DataFrame({"scenario_id": z["scenario_id"].astype(str), "src": host, "k0": k0, "k1": k1, "score": z["score"]})[ok]
    assert (d.k1 - d.k0 <= 1).all()
    two = d[d.k1 > d.k0]
    e = pd.concat([d.assign(win=d.k0), two.assign(win=two.k1)], ignore_index=True)
    return e[e.win >= 2]


class Method:
    def __init__(self, units, frag, threads=8):
        self.units, self.frag, self.threads = units, frag, threads
        self.default = {"learning_rate": 0.01, "batch_size": 1024, "kernels": 64, "regularization": None, "dropout": None}
        self.space = lambda r: {k: v[r.integers(len(v))] for k, v in GRID.items()}
        self.dev = sorted(units.scenario_id.unique())

    def run(self, cfg, seed, train_part, targets):
        role = N.roles(N.load_splits(), seed)
        pick = lambda r: [s for s in self.dev if role[N.group_key(s)] == r and (train_part != "main" or "_main_" in s)]
        with tempfile.TemporaryDirectory(dir=os.path.join(REPO, "results", "dev")) as tmp:
            w = lambda name, ids: (open(os.path.join(tmp, name), "w").write("\n".join(ids) + "\n"), os.path.join(tmp, name))[1]
            cmd = [PY, os.path.join(HERE, "lucid_run.py"), "--frag", self.frag, "--train", w("train.txt", pick("train")),
                   "--val", w("val.txt", pick("val")), "--cfg", json.dumps(cfg), "--out", tmp, "--threads", str(self.threads),
                   "--score"] + [f"{k}={w(k + '.txt', sorted(u.scenario_id.unique()))}" for k, (_, u) in targets.items()]
            subprocess.run(cmd, check=True)
            fit = json.load(open(os.path.join(tmp, "fit.json")))
            print(f"  LUCID {cfg} seed {seed} {train_part}: {fit['epochs']} epochs, {fit['fit_s']:.0f} s", flush=True)
            return {k: E.unit_max(u, *(lambda e: (e[["scenario_id", "src", "win"]], e.score.to_numpy()))(elements(os.path.join(tmp, f"{k}.npz"))))
                    for k, (_, u) in targets.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--frag", required=True)
    ap.add_argument("--units", default=E.DEV_UNITS); ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default="")
    ap.add_argument("--name", default="LUCID_masked"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--out", required=True)
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    M = Method(units, a.frag, a.threads)
    if a.cmd == "tune":
        E.tune(M, a.name, 9, os.path.join(a.out, a.name), units, ref_root=a.ref)
    else:
        cfg = json.load(open(os.path.join(a.tuned, "LUCID_masked", "selection.json")))["config"]
        E.final(M, a.name, cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
