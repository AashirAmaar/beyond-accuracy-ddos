#!/usr/bin/env python3
"""TABLE "SHAP Feature Importance, XGBoost, S4" -- ported from the Colab notebook (analysis/colab_untitled12.py,
"SHAP Analysis -- S4 Setting"). Note: as run there, this uses the full original dataset (not the 20% sample)
and a scenario-level GroupShuffleSplit (seed 42), then mean |SHAP| over 2,000 test rows (random_state 42).

    python3 analysis/shap_s4.py --out results/<run>
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import S4, load
from sklearn.model_selection import GroupShuffleSplit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import xgboost as xgb
    df = load("original", S4 + ["attack_flag", "scenario_id"])
    y, groups = df["attack_flag"], df["scenario_id"].astype(str)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df[S4], y, groups))
    model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42,
                              eval_metric="logloss", verbosity=0, n_jobs=-1)
    model.fit(df[S4].iloc[tr], y.iloc[tr])
    X_shap = df[S4].iloc[te].sample(2000, random_state=42)
    # exact TreeSHAP (path-dependent), identical to shap.TreeExplainer(model).shap_values -- checked on
    # xgboost 3.0.5, where shap 0.49 can still read the model; newer xgboost needs this native route
    sv = model.get_booster().predict(xgb.DMatrix(X_shap), pred_contribs=True)[:, :-1]
    imp = pd.DataFrame({"feature": S4, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(a.out, "shap_s4.csv"), index=False)
    print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
