#!/usr/bin/env python3
"""EXP17: Kitsune under the common protocol on its subset (plan §2.5, §2.10; D14, D15, D16; final-run code).

    python3 analysis/baselines/kitsune_method.py tune --ref <reference dir> --out <dir> [--jobs 6]
    python3 analysis/baselines/kitsune_method.py final --tuned <dir> --out <dir> --name Kitsune_raw|Kitsune_masked

Scenarios: the committed subset `experiments/nsb2p/kitsune_subset_dev.csv` (96 dev scenarios, KITSUNE_SUBSET.md);
units = the CRITERIA A.2 units of those scenarios. Per scenario and input (raw / masked, D16), kitsune_adapter.py
writes the TSV (temporary, deleted after use), kitsune_multi.py runs the official extractor once with one official
KitNET per requested max-autoencoder size (D15 grace: packets before 2.0 s), and the unit elements (max RMSE of the
host's packets to the server per window) are cached under <out>/elements/. Kitsune is unsupervised and trained per
scenario on its own grace period, so nothing is fit on the training groups; the split seed only selects which
scenarios set the threshold (validation groups) and which are evaluated. Search (plan §2.10): max AE size
{3, 5, 7, 10, 15, 20, 25} (default 10), all seven sizes computed in one pass on split seed 42's validation scenarios;
searched on the masked input, reused for raw.

Author decision 2026-11-30 (Kitsune at ~80-100 packets/s with seven KitNETs per pass; the seed-42 search would have
needed about ten more days): `tune --cached-only` searches and confirms only on the scenarios whose elements of all
seven sizes already exist under <out>/elements/ (copied from the stopped search; nothing is computed, a missing
element is an error), and `final --subset <csv>` evaluates the selected size on a smaller subset
(KITSUNE_SUBSET.md, addendum of 2026-11-30).
"""
import argparse, json, os, subprocess, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import nsb2p_pcap as P  # noqa: E402

PYK = os.path.join(REPO, "external/kitsune/.venv/bin/python")
SIZES = [3, 5, 7, 10, 15, 20, 25]
SUBSET = os.path.join(REPO, "experiments/nsb2p/kitsune_subset_dev.csv")
DEV_SIM = os.path.join(REPO, "results/2026-11-25_EXP15_nsb2p_dev/sim")


def _one(sim, sid, masked, sizes, out_npz, tmp):
    stem = os.path.join(tmp, f"{sid}_gateway" + ("_masked" if masked else ""))
    try:
        subprocess.run([sys.executable, os.path.join(HERE, "kitsune_adapter.py"), "--sim", sim, "--ids", "/dev/stdin",
                        "--out", tmp] + (["--masked"] if masked else []), input=sid + "\n", text=True, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([PYK, os.path.join(HERE, "kitsune_multi.py"), stem + ".tsv", out_npz, "--max-ae", *map(str, sizes),
                        "--server", N.SERVER], check=True)
    finally:
        for ext in (".tsv", ".json"):
            if os.path.exists(stem + ext): os.remove(stem + ext)


class Method:
    def __init__(self, units, out, inp="masked", sim=DEV_SIM, jobs=6, subset=SUBSET, cached_only=False):
        self.ids = sorted(pd.read_csv(subset).scenario_id)
        self.cached_only = cached_only
        self.units = units[units.scenario_id.isin(self.ids)]
        self.out, self.inp, self.sim, self.jobs = out, inp, sim, jobs
        self.eval_units = None                    # EXP19: units of the evaluation subset (main)
        self.default = {"max_ae": 10}
        self.space = lambda r: {"max_ae": int(r.choice(SIZES))}
        self.edir = os.path.join(out, "elements", inp); os.makedirs(self.edir, exist_ok=True)
        self.tmp = os.path.join(REPO, "results", "dev", "kitsune_tmp"); os.makedirs(self.tmp, exist_ok=True)

    def _path(self, sid, m):
        return os.path.join(self.edir, f"{sid}__m{m}.npz")

    def ensure(self, ids, sizes):
        todo = [(s, [m for m in sizes if not os.path.exists(self._path(s, m))]) for s in ids]
        todo = [(s, ms) for s, ms in todo if ms]
        if self.cached_only and todo:
            raise RuntimeError(f"--cached-only: {len(todo)} scenarios without elements, e.g. {todo[0]}")
        Parallel(self.jobs)(delayed(self._run)(s, ms) for s, ms in todo)

    def _run(self, sid, ms):
        f = os.path.join(self.edir, f"{sid}__multi_{'_'.join(map(str, ms))}.npz")
        _one(self.sim, sid, self.inp == "masked", ms, f, self.tmp)
        z = dict(np.load(f))
        for j, m in enumerate(z["sizes"]):
            part = self._path(sid, int(m))[:-4] + ".part.npz"   # written whole, then renamed (EXP19 copies elements)
            np.savez_compressed(part, src=z["src"], win=z["win"], rmse=z["rmse"][:, j],
                                packets=z["packets"], wall_s=z["wall_s"], sizes_in_pass=z["sizes"])
            os.replace(part, self._path(sid, int(m)))
        os.remove(f)

    def run(self, cfg, seed, train_part, targets):
        out = {}
        for name, (feat, u) in targets.items():
            ids = sorted(set(u.scenario_id) & set(self.ids))
            self.ensure(ids, [cfg["max_ae"]])
            el = []
            for s in ids:
                z = np.load(self._path(s, cfg["max_ae"]))
                el.append(pd.DataFrame({"scenario_id": s, "src": [P.ip_str(x) for x in z["src"]], "win": z["win"], "score": z["rmse"]}))
            el = pd.concat(el, ignore_index=True)
            out[name] = E.unit_max(u, el[["scenario_id", "src", "win"]], el.score.to_numpy())
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tune", "final"]); ap.add_argument("--units", default=E.DEV_UNITS)
    ap.add_argument("--ref", default=""); ap.add_argument("--tuned", default=""); ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--name", default="Kitsune_masked"); ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=SUBSET); ap.add_argument("--cached-only", action="store_true")
    ap.add_argument("--sim", default=DEV_SIM, help="EXP19: a folder with the dev and the evaluation scenarios' files")
    ap.add_argument("--eval-subset", default="", help="EXP19: Kitsune subset of the evaluation scenarios (csv)")
    E.add_eval_args(ap)
    a = ap.parse_args()
    units = E.load_units(a.units)
    inp = "raw" if a.name.endswith("_raw") else "masked"
    M = Method(units, a.out, inp, sim=a.sim, jobs=a.jobs, subset=a.subset, cached_only=a.cached_only)
    if a.eval_units:                              # EXP19: evaluation units = the evaluation subset's units
        eids = sorted(pd.read_csv(a.eval_subset).scenario_id); ue = E.load_units(a.eval_units)
        M.eval_units = ue[ue.scenario_id.isin(eids)]; M.ids = sorted(set(M.ids) | set(eids))
    if a.cmd == "tune" and a.cached_only:   # author decision 2026-11-30: search and confirm on the cached scenarios only
        M.ids = [s for s in M.ids if all(os.path.exists(M._path(s, m)) for m in SIZES)]
        M.units = M.units[M.units.scenario_id.isin(M.ids)]
        print(f"[{a.name}] cached-only: {len(M.ids)} scenarios with all sizes; validation scenarios per seed: "
              + ", ".join(f"{s}: {E.role_units(M.units, s, 'val').scenario_id.nunique()}" for s in N.SEEDS), flush=True)
        E.tune(M, a.name, 11, os.path.join(a.out, a.name), M.units, ref_root=a.ref)
    elif a.cmd == "tune":
        M.ensure(sorted(set(E.role_units(M.units, E.SEARCH_SEED, "val").scenario_id)), SIZES)   # whole space, one pass
        E.tune(M, a.name, 11, os.path.join(a.out, a.name), M.units, ref_root=a.ref)
    else:
        cfg = json.load(open(os.path.join(a.tuned, "Kitsune_masked", "selection.json")))["config"]
        E.final(M, a.name, cfg, a.out, E.eval_targets(a, M.units, eval_units=M.eval_units),
                train_parts=("all",), seeds=E.eval_seeds(a))


if __name__ == "__main__":
    main()
