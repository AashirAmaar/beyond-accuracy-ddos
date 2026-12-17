#!/usr/bin/env python3
"""RQ1/RQ2/RQ4/RQ5 model grid: dataset version x split protocol x seed x feature setting x model.

    python3 analysis/grid.py --out results/<run> [--versions original,balanced] [--protocols row,scenario,config]
                             [--settings S1,S2,S3,S4] [--models RF,XGBoost,...] [--seeds 0,1,2,3,4]
                             [--sample-frac 0.2] [--sample-seed 42]

Appends one row per fit to grid.csv (all metrics, incl. FPR per benign protocol and A_h) and the per-window
confusion counts to grid_windows.csv. Fits already in grid.csv are skipped, so a stopped run resumes.
"""
import argparse, os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MODELS, SEEDS, SETTINGS, SAMPLE_FRAC, SAMPLE_SEED, deterministic, features, load_sample,
                    make_model, metrics, per_window, split)

KEY = ["version", "protocol", "seed", "setting", "model"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--versions", default="original,balanced")
    ap.add_argument("--protocols", default="row,scenario,config")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--sample-frac", type=float, default=SAMPLE_FRAC)
    ap.add_argument("--sample-seed", type=int, default=SAMPLE_SEED)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_path, win_path = os.path.join(a.out, "grid.csv"), os.path.join(a.out, "grid_windows.csv")
    done = set()
    if os.path.exists(res_path):
        done = set(map(tuple, pd.read_csv(res_path)[KEY].astype(str).values))

    for version in a.versions.split(","):
        df = load_sample(version, a.sample_frac, a.sample_seed)
        print(f"{version}: {len(df):,} records, {df['scenario_id'].nunique()} scenarios", flush=True)
        for protocol in a.protocols.split(","):
            for seed in map(int, a.seeds.split(",")):
                tr, te = split(df, protocol, seed)
                test = df.iloc[te]
                for setting in a.settings.split(","):
                    X = features(df, setting)
                    Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], df["y"].iloc[tr]
                    for model in a.models.split(","):
                        key = (version, protocol, str(seed), setting, model)
                        if key in done:
                            continue
                        t0 = time.time()
                        m = deterministic(make_model(model).fit(Xtr, ytr))
                        t1 = time.time()
                        pred = m.predict(Xte)
                        t2 = time.time()
                        row = dict(zip(KEY, key)) | {"sample_frac": a.sample_frac, "sample_seed": a.sample_seed,
                                                     "n_train": len(tr), "fit_s": t1 - t0, "predict_s": t2 - t1}
                        row |= metrics(test, pred)
                        pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path),
                                                   index=False)
                        w = per_window(test, pred)
                        for k, v in zip(KEY, key):
                            w.insert(len(w.columns), k, v)
                        w.to_csv(win_path, mode="a", header=not os.path.exists(win_path), index=False)
                        print(f"{' '.join(key)}  F1 {row['f1']:.4f}  BA {row['ba']:.4f}  "
                              f"FPR tcp {row['fpr_tcp']:.4f} udp {row['fpr_udp']:.4f}  {t1 - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
