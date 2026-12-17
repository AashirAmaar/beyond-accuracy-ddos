#!/usr/bin/env python3
"""EXP07: SHAP and hard-UDP transfer as the Methods state, and the LogReg diagnostic (experiments/EXP07_methods_reruns.md).

    python3 analysis/methods_reruns.py --out results/<run> [--parts shap,transfer,logreg]

shap      XGBoost (common.make_model, Table VII) on S4, `original` 20% scenario sample, configuration split,
          common.SEEDS; exact TreeSHAP (pred_contribs, as shap_s4.py) on 2,000 test records per seed (random_state 42).
          -> shap_methods.csv (seed, feature, mean_abs_shap, rank), shap_methods_summary.csv (mean, sd, mean rank)
transfer  trained on the released `balanced` version ("the standard balanced dataset", Table "Hard-Scenario
          Transfer"), S3, the four tree models with Table VII hyperparameters (common.make_model); tested without
          retraining on all of `hard_udp`. Attack is the positive class.
          -> transfer_methods.csv (model, accuracy, f1, precision, recall, fpr, fpr per benign class)
logreg    A5 diagnostic: LogReg variants on `balanced` and `original` (20% sample), config and row splits, S1-S4,
          common.SEEDS: rebuild (StandardScaler + lbfgs, max_iter 1000), unscaled default (lbfgs, max_iter 100),
          unscaled lbfgs max_iter 1000, unscaled liblinear.  -> logreg_variants.csv
The cited tables' scripts (shap_s4.py, transfer.py) are unchanged.
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BEHAVIOUR, S4, SEEDS, deterministic, features, load, load_sample, make_model, metrics, split

KEYS = ["scenario_id", "flow_id"]


def shap_part(out):
    import xgboost as xgb
    df = load_sample("original")
    rows = []
    for seed in SEEDS:
        tr, te = split(df, "config", seed)
        m = make_model("XGBoost").fit(df[S4].iloc[tr], df["y"].iloc[tr])
        X = df[S4].iloc[te].sample(2000, random_state=42)
        sv = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        imp = pd.DataFrame({"seed": seed, "feature": S4, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        imp["rank"] = imp.mean_abs_shap.rank(ascending=False).astype(int)
        rows.append(imp)
        print(imp.sort_values("rank").to_string(index=False), flush=True)
    r = pd.concat(rows)
    r.to_csv(os.path.join(out, "shap_methods.csv"), index=False)
    s = r.groupby("feature").agg(mean_abs_shap=("mean_abs_shap", "mean"), sd=("mean_abs_shap", "std"),
                                 mean_rank=("rank", "mean")).sort_values("mean_abs_shap", ascending=False)
    s.reset_index().to_csv(os.path.join(out, "shap_methods_summary.csv"), index=False)
    print(s.round(4).to_string())


def transfer_part(out):
    train = load("balanced", BEHAVIOUR + ["attack_flag", "protocol"])
    hard = load("hard_udp", BEHAVIOUR + ["attack_flag", "protocol", "dst_port", "src_port"])
    hard["y"] = hard["attack_flag"].astype(int)
    cls = np.select([hard.attack_flag == 1, hard.protocol == "UDP", hard.dst_port == 5000],
                    ["attack", "benign_udp", "benign_tcp_fwd"], "benign_tcp_rev")
    rows = []
    for model in ["RF", "XGBoost", "LightGBM", "CatBoost"]:
        m = deterministic(make_model(model).fit(train[BEHAVIOUR], train["attack_flag"].astype(int)))
        pred = np.asarray(m.predict(hard[BEHAVIOUR])).astype(int)
        r = {"model": model, "n_train": len(train)} | metrics(hard, pred)
        for c in ("benign_tcp_fwd", "benign_tcp_rev", "benign_udp"):
            r[f"fpr_{c}"] = float(pred[cls == c].mean())
        rows.append(r)
        print(model, {k: round(r[k], 4) for k in ("accuracy", "f1", "precision", "recall", "fpr")}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "transfer_methods.csv"), index=False)


def logreg_model(variant):
    from sklearn.linear_model import LogisticRegression
    if variant == "rebuild":
        return make_model("LogReg")
    if variant == "unscaled_default":
        return LogisticRegression()
    if variant == "unscaled_iter1000":
        return LogisticRegression(max_iter=1000)
    if variant == "unscaled_liblinear":
        return LogisticRegression(solver="liblinear")
    raise ValueError(variant)


def logreg_part(out):
    path = os.path.join(out, "logreg_variants.csv")
    variants = ["rebuild", "unscaled_default", "unscaled_iter1000", "unscaled_liblinear"]
    for version in ("balanced", "original"):
        df = load_sample(version)
        for protocol in ("config", "row"):
            for seed in SEEDS:
                tr, te = split(df, protocol, seed)
                for setting in ("S1", "S2", "S3", "S4"):
                    X = features(df, setting)
                    for v in variants:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            m = logreg_model(v).fit(X.iloc[tr], df["y"].iloc[tr])
                        pred = m.predict(X.iloc[te])
                        r = {"version": version, "protocol": protocol, "seed": seed, "setting": setting,
                             "variant": v} | metrics(df.iloc[te], pred)
                        pd.DataFrame([r]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                print(version, protocol, seed, flush=True)
    r = pd.read_csv(path)
    print(r.groupby(["version", "protocol", "setting", "variant"]).f1.agg(["mean", "std"]).round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--parts", default="shap,transfer,logreg")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = a.parts.split(",")
    if "shap" in parts:
        shap_part(a.out)
    if "transfer" in parts:
        transfer_part(a.out)
    if "logreg" in parts:
        logreg_part(a.out)


if __name__ == "__main__":
    main()
