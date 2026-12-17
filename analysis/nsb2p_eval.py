"""Tuning and evaluation engine of EXP16/EXP17 (plan §2.3, §2.10, §2.11; final-run code).

A method module provides  default (dict), space(rng) -> dict, and run(cfg, seed, train_part, targets) -> {name: unit
scores}, where targets = {name: (feat_dir, units)} and the scores are aligned with the rows of units. Fitting always
uses the dev scenarios of the training groups of the split seed (train_part "all" or "main", criterion 2).

  tune(...)    20 trials on split seed 42's validation units (trial 0 = default, then seeded draws), objective =
               benign-UDP FPR at the fixed reference recall r*_seed (tie: all-benign FPR); then the best trial and the
               default on the validation units of all five seeds; the best is adopted only if its mean is lower by
               more than the larger seed SD. trials.csv, confirm.csv, selection.json; unit scores cached per
               (configuration, seed) in cache/ (resumable)
  final(...)   the adopted configuration fit per split seed and training part, scoring the given targets; writes
               scores/<method>__<train_part>__s<seed>__<target>.npz (unit row index, score)
"""
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsb2p_common as N  # noqa: E402

N_TRIALS, SEARCH_SEED, DRAW_SEED = 20, 42, 20261127
DEV_UNITS = os.path.join(N.REPO, "results/2026-11-27_EXP16_splits/units.parquet")
DEV_FEAT = os.path.join(N.REPO, "results/2026-11-25_EXP15_nsb2p_dev_features")


def free_workers():
    """Shut down joblib's reusable loky workers: idle workers keep their heap (about 0.5 GB each after a feature
    pass), which on a 15 GB machine is the difference between a fit that runs and one the OOM killer stops."""
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor().shutdown(wait=True)


def load_units(path=DEV_UNITS):
    u = pd.read_parquet(path)
    for c in u.columns[u.dtypes == object]:   # memory (2026-11-27 OOM): one shared str object per distinct value;
        u[c] = u[c].astype("category").astype(object)   # dtype (object) and values unchanged; 1.16 -> ~0.2 GB
    return u


def role_units(u, seed, role, part=None, splits=None):
    r = u.group.map(N.roles(splits if splits is not None else N.load_splits(), seed))
    m = (r == role).to_numpy()
    if part is not None: m &= (u.part == part).to_numpy()
    return u[m]


def add_eval_args(ap):
    """EXP19 (plan experiments/EXP19_final_sealed.md): evaluation scenarios other than the dev test groups."""
    ap.add_argument("--eval-units", default="", help="units table of the evaluation scenarios (sealed; mock: dev); "
                    "default: the dev test groups (rehearsal)")
    ap.add_argument("--eval-feat", default="", help="capture_features folder of the evaluation scenarios")
    ap.add_argument("--eval-role", default="test", help="role of the evaluation units' groups (EXP19: test; mock: val)")
    ap.add_argument("--eval-name", default="sealed", help="score-file target name of the evaluation scenarios")
    ap.add_argument("--seeds", default="", help="comma-separated split seeds (default all five; mock: 42)")


def eval_seeds(a):
    return [int(s) for s in a.seeds.split(",")] if getattr(a, "seeds", "") else list(N.SEEDS)


def eval_targets(a, units, feat=DEV_FEAT, eval_units=None):
    """targets_fn for final(): dev validation units ("val", thresholds) and the evaluation units: the dev test groups
    (default) or, with --eval-units, the units of that table whose group has --eval-role in the split seed."""
    if not getattr(a, "eval_units", ""):
        return lambda seed, tp: {r: (feat, role_units(units, seed, r)) for r in ("val", "test")}
    ue = eval_units if eval_units is not None else load_units(a.eval_units)
    ef = a.eval_feat or feat
    return lambda seed, tp: {"val": (feat, role_units(units, seed, "val")), a.eval_name: (ef, role_units(ue, seed, a.eval_role))}


def unit_max(units, keys, score):
    """keys: DataFrame (scenario_id, src, win) of elements, score aligned with it. Max per unit; -inf if none."""
    pos = pd.Series(np.arange(len(units)), index=pd.MultiIndex.from_frame(units[["scenario_id", "src", "win"]]))
    i = pos.reindex(pd.MultiIndex.from_frame(keys[["scenario_id", "src", "win"]].astype({"win": units.win.dtype}))).to_numpy()
    ok = ~np.isnan(i)
    out = np.full(len(units), -np.inf)
    np.maximum.at(out, i[ok].astype(np.int64), np.asarray(score, float)[ok])
    return out


def ref_recall(out_root, seed):
    r = pd.read_csv(os.path.join(out_root, "reference_recall.csv")).set_index("seed").r_star
    return float(r.loc[seed])


def objective(score, u, r):
    y, c = u.y.to_numpy(), u.cls.to_numpy()
    t = N.thr_recall(score, y, r)
    if np.isnan(t):                       # recall r not reachable (units without elements): everything covered flagged
        t = np.min(score[np.isfinite(score)])
    m = N.rates(score, y, c, t)
    return {"thr": t, "recall": m["recall"], "fpr_udp": m["fpr_udp"], "fpr_benign": m["fpr_benign"],
            "coverage": float(np.isfinite(score).mean())}


def _key(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def draws(default, space, method_no, n=N_TRIALS):
    rng = np.random.default_rng([DRAW_SEED, method_no])
    cfgs, seen = [default], {_key(default)}
    fixed = space(None) if callable(space) and getattr(space, "fixed", False) else None
    if fixed is not None:                 # a method with a fixed list of trials (e.g. CARD's design candidates first)
        for c in fixed:
            if _key(c) not in seen and len(cfgs) < n: cfgs.append(c); seen.add(_key(c))
    tries = 0
    while len(cfgs) < n and tries < 10000:
        c = space(rng); tries += 1
        if _key(c) not in seen: cfgs.append(c); seen.add(_key(c))
    return cfgs


def _cached(mod, cfg, seed, train_part, u, feat, out):
    p = os.path.join(out, "cache", f"{_key(cfg)}_{train_part}_s{seed}.npy")
    if os.path.exists(p): return np.load(p), 0.0
    os.makedirs(os.path.dirname(p), exist_ok=True)
    t0 = time.time()
    s = mod.run(cfg, seed, train_part, {"val": (feat, u)})["val"]
    np.save(p, s)
    return s, time.time() - t0


def tune(mod, method, method_no, out, units=None, feat=DEV_FEAT, ref_root=None, train_part="all", part=None):
    """part: restrict the validation units to one part (None = all)."""
    os.makedirs(out, exist_ok=True)
    units = load_units() if units is None else units
    ref_root = ref_root or out
    cfgs = draws(mod.default, mod.space, method_no)
    rows = []
    for i, cfg in enumerate(cfgs):
        u = role_units(units, SEARCH_SEED, "val", part)
        s, sec = _cached(mod, cfg, SEARCH_SEED, train_part, u, feat, out)
        rows.append({"method": method, "trial": i, "key": _key(cfg), "config": json.dumps(cfg, sort_keys=True, default=str),
                     "seconds": sec} | objective(s, u, ref_recall(ref_root, SEARCH_SEED)))
        pd.DataFrame(rows).to_csv(os.path.join(out, "trials.csv"), index=False)
        print(f"[{method}] trial {i}: {rows[-1]['fpr_udp']:.4f} (recall {rows[-1]['recall']:.4f}, {sec:.0f} s) {cfg}", flush=True)
    T = pd.DataFrame(rows)
    best = int(T.sort_values(["fpr_udp", "fpr_benign", "trial"]).trial.iloc[0])
    conf = []
    for seed in N.SEEDS:
        u = role_units(units, seed, "val", part)
        for name, i in (("default", 0), ("best", best)):
            s, sec = _cached(mod, cfgs[i], seed, train_part, u, feat, out)
            conf.append({"method": method, "seed": seed, "which": name, "trial": i, "seconds": sec} | objective(s, u, ref_recall(ref_root, seed)))
            if best == 0: conf.append(conf[-1] | {"which": "best"}); break
        pd.DataFrame(conf).to_csv(os.path.join(out, "confirm.csv"), index=False)
    C = pd.DataFrame(conf).groupby("which").fpr_udp.agg(["mean", "std"])
    adopt = best != 0 and C.loc["best", "mean"] < C.loc["default", "mean"] - max(C.loc["best", "std"], C.loc["default", "std"])
    sel = {"method": method, "best_trial": best, "adopted_trial": best if adopt else 0,
           "config": cfgs[best if adopt else 0], "default_mean": C.loc["default", "mean"], "default_sd": C.loc["default", "std"],
           "best_mean": C.loc["best", "mean"], "best_sd": C.loc["best", "std"], "rule": "adopt best only if lower by > max SD"}
    json.dump(sel, open(os.path.join(out, "selection.json"), "w"), indent=1, default=str)
    print(f"[{method}] selection: trial {sel['adopted_trial']} (best {best}); default {C.loc['default','mean']:.4f}±{C.loc['default','std']:.4f}, "
          f"best {C.loc['best','mean']:.4f}±{C.loc['best','std']:.4f}", flush=True)
    return sel


def final(mod, method, cfg, out, targets_fn, train_parts=("all", "main"), seeds=N.SEEDS):
    """targets_fn(seed, train_part) -> {name: (feat, units)}; writes the unit scores of every target."""
    d = os.path.join(out, "scores"); os.makedirs(d, exist_ok=True)
    for seed in seeds:
        for tp in train_parts:
            tg = targets_fn(seed, tp)
            todo = {k: v for k, v in tg.items() if not os.path.exists(os.path.join(d, f"{method}__{tp}__s{seed}__{k}.npz"))}
            if not todo: continue
            t0 = time.time()
            res = mod.run(cfg, seed, tp, todo)
            for k, s in res.items():
                np.savez_compressed(os.path.join(d, f"{method}__{tp}__s{seed}__{k}.npz"), idx=todo[k][1].index.to_numpy(), score=s.astype(np.float32))
            print(f"[{method}] final seed {seed} {tp}: {list(res)} {time.time() - t0:.0f} s", flush=True)
