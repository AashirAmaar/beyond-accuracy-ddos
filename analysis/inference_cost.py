#!/usr/bin/env python3
"""EXP02: inference cost at deployment (experiments/EXP02_inference_cost.md).

    python3 analysis/inference_cost.py --out results/<run> --transformer results/<EXP12 run>/model_42.pt [--reps 1000]

Prepare (this process, .venv): fit the five models on S1-S4 (`original` 20% sample, configuration split, seed 42,
common.make_model) and save them; cut the batches: all records of window 4 of one sampled scenario per N_udp in
{100, 300, 1000, 2000, 3000} (n_tcp = 5), taken from the training sample's own encoded feature matrix, plus a
single record (batch 1). For the Transformer (EXP12 model of seed 42, S4): the same flows' sequences.
Measure (one fresh subprocess per model x setting, .venv or .venv-dl): for threads in {1, 8}: 50 warm-up calls,
then `reps` timed calls of predict_proba + threshold (Transformer: forward pass + argmax at each flow's position in
window 4); wall time per call (perf_counter), CPU time per call (process_time), peak RSS (VmHWM) after loading the model and
the batches minus the peak after importing the model's libraries. Feature extraction and I/O are excluded.
latency.csv, resources.csv, hardware.json
"""
import argparse, json, os, pickle, platform, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
NS = [100, 300, 1000, 2000, 3000]
THREADS = [1, 8]


def rss_mb():
    """Peak resident memory of this process image (VmHWM, MB). Not getrusage's ru_maxrss: on Linux that counter
    survives fork + exec, so a worker started by the data-holding parent would report the parent's peak."""
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("VmHWM not found in /proc/self/status")


def worker(job):
    """Runs in a fresh interpreter: python inference_cost.py --worker <job.json>."""
    j = json.load(open(job))
    # import every library the model needs first, so the baseline RSS excludes the libraries (plan §2, Memory)
    from threadpoolctl import threadpool_limits
    if j["model"] == "Transformer":
        import torch
        torch.set_num_interop_threads(1)   # one forward pass per call: only intra-op threads (set_num_threads) are timed
        sys.path.insert(0, HERE)
        from transformer import CausalTransformer
    else:
        import sklearn, sklearn.ensemble, sklearn.linear_model, sklearn.pipeline, sklearn.preprocessing
        import xgboost, lightgbm, catboost
    base = rss_mb()   # ru_maxrss is a high-water mark, so the RSS after imports is also the baseline peak
    batches = dict(np.load(j["batches"]))
    if j["model"] == "Transformer":
        ck = torch.load(j["path"], weights_only=False)
        m = CausalTransformer(len(ck["features"]), ck["L"]); m.load_state_dict(ck["state"]); m.eval()
        mu, sd = ck["mu"], ck["sd"]
        assert not torch.cuda.is_available(), "EXP02 times every model on the CPU (PyTorch CPU build, environment-dl.txt)"
        device = f"cpu (torch {torch.__version__})"

        def call(b):
            x = torch.from_numpy((batches[f"{b}_X"] - mu) / sd); mk = torch.from_numpy(batches[f"{b}_mask"])
            x[~mk] = 0.0
            with torch.no_grad():
                out = m(x, mk)
            return out[torch.arange(len(x)), torch.from_numpy(batches[f"{b}_pos"])].argmax(-1)
        def set_threads(k):
            global _limit
            _limit = threadpool_limits(k)   # OpenMP/BLAS pools as for the other models
            torch.set_num_threads(k)
    else:
        m = pickle.load(open(j["path"], "rb"))
        name = j["model"]
        lib = {"XGBoost": xgboost, "LightGBM": lightgbm, "CatBoost": catboost}.get(name, sklearn)
        device = f"cpu ({lib.__name__.replace('sklearn', 'scikit-learn')} {lib.__version__})"
        kw = {}   # CatBoost: a fitted model's params are frozen; its thread count is an argument of predict_proba
        call = lambda b: (m.predict_proba(batches[f"{b}_X"], **kw)[:, 1] >= 0.5)

        def set_threads(k):
            global _limit
            _limit = threadpool_limits(k)
            if name in ("RF", "XGBoost", "LightGBM"):
                m.set_params(n_jobs=k)
            elif name == "CatBoost":
                kw["thread_count"] = k
    rows = []
    for k in THREADS:
        set_threads(k)
        for b in j["names"]:
            for _ in range(j["warmup"]):
                call(b)
            wall, cpu = np.empty(j["reps"]), np.empty(j["reps"])
            for r in range(j["reps"]):
                t0, c0 = time.perf_counter(), time.process_time()
                call(b)
                wall[r], cpu[r] = time.perf_counter() - t0, time.process_time() - c0
            n = int(batches[f"{b}_n"])
            rows.append({"model": j["model"], "setting": j["setting"], "device": device, "threads": k, "batch": b, "batch_flows": n,
                         "median_ms": 1e3 * np.median(wall), "p95_ms": 1e3 * np.percentile(wall, 95),
                         "p99_ms": 1e3 * np.percentile(wall, 99), "median_us_per_record": 1e6 * np.median(wall) / n,
                         "cpu_cores_used": float(cpu.sum() / wall.sum())})
    json.dump({"rows": rows, "peak_rss_mb": rss_mb(), "base_rss_mb": base}, open(j["result"], "w"))


def prepare(a):
    sys.path.insert(0, HERE)
    import pandas as pd
    from common import MODELS, S4, features, load_sample, make_model, split
    df = load_sample("original")
    tr, te = split(df, "config", 42)
    w4 = df[(df.window_start == 4) & (df.n_tcp == 5)]
    picks = {}
    for n in NS:
        sids = sorted(w4[w4.n_attackers == n].scenario_id.astype(str).unique())
        assert sids, f"no sampled scenario with N_udp = {n}"
        picks[n] = sids[0]
    rows_by = {n: np.flatnonzero((df.scenario_id.astype(str) == s).to_numpy() & (df.window_start == 4).to_numpy())
               for n, s in picks.items()}
    jobs = []
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    for setting in ["S1", "S2", "S3", "S4"]:
        X = features(df, setting).to_numpy(dtype=np.float64)
        bat = {}
        for n, r in rows_by.items():
            bat[f"N{n}_X"], bat[f"N{n}_n"] = X[r], len(r)
        bat["single_X"], bat["single_n"] = X[rows_by[100][:1]], 1
        bpath = os.path.join(a.out, "models", f"batches_{setting}.npz"); np.savez(bpath, **bat)
        for model in MODELS:
            m = make_model(model).fit(X[tr], df["y"].to_numpy()[tr])
            path = os.path.join(a.out, "models", f"{model}_{setting}.pkl"); pickle.dump(m, open(path, "wb"))
            jobs.append({"model": model, "setting": setting, "path": path, "batches": bpath, "size_mb": os.path.getsize(path) / 2**20})
            print("fitted", model, setting, flush=True)
    if a.transformer:
        import seq_data
        seq = seq_data.build(df, S4)
        first = df.groupby(["scenario_id", "flow_id"], observed=True).window_start.transform("min").to_numpy()
        bat = {}
        rec_to_flow = np.full(len(df), -1); fl, ps = np.nonzero(seq["mask"]); rec_to_flow[seq["rec"][fl, ps]] = fl
        for n, r in rows_by.items():
            f = rec_to_flow[r]
            bat[f"N{n}_X"], bat[f"N{n}_mask"] = seq["X"][f], seq["mask"][f]
            bat[f"N{n}_pos"], bat[f"N{n}_n"] = (4 - first[r]).astype(np.int64), len(r)
        f1 = rec_to_flow[rows_by[100][:1]]
        bat["single_X"], bat["single_mask"], bat["single_pos"], bat["single_n"] = seq["X"][f1], seq["mask"][f1], (4 - first[rows_by[100][:1]]).astype(np.int64), 1
        bpath = os.path.join(a.out, "models", "batches_transformer.npz"); np.savez(bpath, **bat)
        jobs.append({"model": "Transformer", "setting": "S4", "path": os.path.abspath(a.transformer), "batches": bpath,
                     "size_mb": os.path.getsize(a.transformer) / 2**20})
    json.dump({"picks": picks}, open(os.path.join(a.out, "batches.json"), "w"))
    return jobs


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return worker(sys.argv[2])
    import argparse, pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--transformer", default="")
    ap.add_argument("--reps", type=int, default=1000); ap.add_argument("--warmup", type=int, default=50)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
    hw = {"cpu": [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0],
          "logical_cores": os.cpu_count(), "python": platform.python_version(), "loadavg_before": os.getloadavg(),
          "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
          if os.path.exists("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") else "n/a"}
    jobs = prepare(a)
    lat, res = [], []
    for j in jobs:
        names = [f"N{n}" for n in NS] + ["single"]
        jf = os.path.join(a.out, "models", f"job_{j['model']}_{j['setting']}.json")
        j |= {"names": names, "reps": a.reps, "warmup": a.warmup, "result": jf.replace("job_", "result_")}
        json.dump(j, open(jf, "w"))
        py = os.path.join(REPO, ".venv-dl/bin/python" if j["model"] == "Transformer" else ".venv/bin/python")
        subprocess.run([py, os.path.abspath(__file__), "--worker", jf], check=True)
        r = json.load(open(j["result"]))
        lat += r["rows"]
        res.append({"model": j["model"], "setting": j["setting"], "peak_rss_mb": r["peak_rss_mb"],
                    "model_and_batch_mb": r["peak_rss_mb"] - r["base_rss_mb"], "model_size_mb": j["size_mb"]})
        print(j["model"], j["setting"], "done", flush=True)
    hw["loadavg_after"] = os.getloadavg()
    pd.DataFrame(lat).to_csv(os.path.join(a.out, "latency.csv"), index=False)
    pd.DataFrame(res).to_csv(os.path.join(a.out, "resources.csv"), index=False)
    json.dump(hw, open(os.path.join(a.out, "hardware.json"), "w"), indent=1)
    l = pd.DataFrame(lat)
    print(l[l.batch == "N3000"].pivot_table(index=["model", "setting"], columns="threads", values="median_ms").round(3).to_string())


if __name__ == "__main__":
    main()
