#!/usr/bin/env python3
"""EXP17: Sec-CDAN under the common protocol (plan §2.5, §2.10; D31; final-run code; analysis environment).

    python3 analysis/baselines/seccdan_method.py tune --bif <masked dir> --ref <reference dir> --out <dir>
    python3 analysis/baselines/seccdan_method.py final --bif <dir> --tuned <dir> --out <dir> --name SecCDAN_raw|SecCDAN_masked

Each fit runs analysis/baselines/seccdan_run.py in Sec-CDAN's environment (source-only = its "baseline" approach;
adaptation only in the final run, D31). Inputs: biflows of seccdan_adapter.py --per-scenario (first 20 packets).
raw = fields PL IAT DIR WIN FLG TTL on raw extraction; masked = IAT DIR WIN FLG TTL on --masked extraction (PL and
non-first fragments removed, D16). Unit score (CRITERIA A.4) = max over the biflows between the host and the server
with one of their scored (first 20) packets in window k; packet times = T_FIRST + cumulative IAT. Search (plan
§2.10): trial 0 = config.yaml (lr 1e-4, batch 64); lr {1e-4, 3e-4, 1e-3} x batch {64, 256, 1024}; searched on the
masked input, reused for raw.
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402

PY = os.path.join(REPO, "external/sec-cdan/.venv/bin/python")
FIELDS = {"raw": ["PL", "IAT", "DIR", "WIN", "FLG", "TTL"], "masked": ["IAT", "DIR", "WIN", "FLG", "TTL"]}


def elements(npz, meta):
    z = np.load(npz); m = pd.read_parquet(meta)
    assert (m["index"].astype(str).to_numpy() == z["index"]).all(), "score order != biflow order"
    ep = m["index"].str.rsplit("_", n=1).str[0].str.split(",")
    src, dst = ep.str[0], ep.str[2]
    host = np.where(src == N.SERVER, dst, src); ok = ((src == N.SERVER) | (dst == N.SERVER)).to_numpy()
    rows = []
    for i in np.flatnonzero(ok):
        t = m.T_FIRST.iat[i] + np.cumsum(np.array(m.IAT.iat[i].split(","), float)) / 1e6
        for k in np.unique(np.floor(t).astype(int)):
            if k >= 2: rows.append((m.SCENARIO.iat[i], host[i], k, z["score"][i]))
    return pd.DataFrame(rows, columns=["scenario_id", "src", "win", "score"])


class Method:
    def __init__(self, units, bif, inp="masked", threads=8, adapt_role=None, adapt_epochs=100):
        self.units, self.bif, self.inp, self.threads, self.adapt_role = units, bif, inp, threads, adapt_role
        self.adapt_epochs = adapt_epochs
        self.default = {"lr": 1e-4, "batch_size": 64}
        self.space = lambda r: {"lr": float(r.choice([1e-4, 3e-4, 1e-3])), "batch_size": int(r.choice([64, 256, 1024]))}
        self.dev = sorted(units.scenario_id.unique())

    def run(self, cfg, seed, train_part, targets):
        role = N.roles(N.load_splits(), seed)
        pick = lambda r: [s for s in self.dev if role[N.group_key(s)] == r and (train_part != "main" or "_main_" in s)]
        with tempfile.TemporaryDirectory(dir=os.path.join(REPO, "results", "dev")) as tmp:
            w = lambda name, ids: (open(os.path.join(tmp, name), "w").write("\n".join(ids) + "\n"), os.path.join(tmp, name))[1]
            cmd = [PY, os.path.join(HERE, "seccdan_run.py"), "--bif", self.bif, "--train", w("train.txt", pick("train")),
                   "--val", w("val.txt", pick("val")), "--cfg", json.dumps(cfg), "--out", tmp, "--threads", str(self.threads),
                   "--fields", *FIELDS[self.inp],
                   "--score"] + [f"{k}={w(k + '.txt', sorted(u.scenario_id.unique()))}" for k, (_, u) in targets.items()]
            if self.adapt_role:   # EXP19 §1.3: adapt to the unlabelled biflows of the evaluation target (never "val")
                ev = sorted({s for k, (_, u) in targets.items() if k != "val" for s in u.scenario_id.unique()})
                assert ev, "adaptation needs an evaluation target"
                cmd += ["--adapt", w("adapt.txt", ev), "--adapt-epochs", str(self.adapt_epochs)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            fit = json.load(open(os.path.join(tmp, "fit.json")))
            print(f"  Sec-CDAN {cfg} seed {seed} {train_part}: {fit}", flush=True)
            out = {}
            for k, (_, u) in targets.items():
                e = elements(os.path.join(tmp, f"{k}.npz"), os.path.join(tmp, f"{k}_meta.parquet"))
                out[k] = E.unit_max(u, e[["scenario_id", "src", "win"]], e.score.to_numpy())
            return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--bif", required=True)
    ap.add_argument("--units", default=E.DEV_UNITS); ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default="")
    ap.add_argument("--name", default="SecCDAN_masked"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--adapt-epochs", type=int, default=100, help="EXP19 §1.3: SecCDAN_adapt_* only (config.yaml 100)")
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    M = Method(units, a.bif, "raw" if a.name.endswith("_raw") else "masked", a.threads,
               adapt_role="eval" if "_adapt_" in a.name else None, adapt_epochs=a.adapt_epochs)
    if a.cmd == "tune":
        E.tune(M, a.name, 10, os.path.join(a.out, a.name), units, ref_root=a.ref)
    else:
        cfg = json.load(open(os.path.join(a.tuned, "SecCDAN_masked", "selection.json")))["config"]
        E.final(M, a.name, cfg, a.out, E.eval_targets(a, units), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
