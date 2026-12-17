#!/usr/bin/env python3
"""TABLE "Hard-Scenario Transfer" -- ported from the Colab notebook (analysis/colab_untitled12.py, the
hard-UDP cells). As run there: train on all normal records + an equal random sample of attack records
(random_state 42, not shuffled) of the original dataset, S3 features plus duration_seconds, default
hyperparameters except n_estimators/iterations=100 and seed 42; test without retraining on the
456,786-record hard-UDP extension. Attack is the positive class.

    python3 analysis/transfer.py --out results/<run>
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BEHAVIOUR, deterministic, load
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

FEATURES = ["tx_bytes_window", "rx_bytes_window", "throughput_mbps", "lost_packets_window", "tcp_goodput_mbps",
            "packet_loss_rate", "delay_seconds", "jitter_seconds", "duration_seconds"]
assert set(FEATURES) - {"duration_seconds"} == set(BEHAVIOUR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="Random Forest,XGBoost,LightGBM,CatBoost")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    full = load("original", FEATURES + ["attack_flag"])
    normal = full[full["attack_flag"] == 0]
    attack = full[full["attack_flag"] == 1].sample(n=len(normal), random_state=42)
    train = pd.concat([normal, attack]).reset_index(drop=True)
    hard = load("hard_udp", FEATURES + ["attack_flag"])
    # the notebook trains with attack = 0, normal = 1 (labels flipped); kept, since it can change tie-breaking
    ytr, yte = 1 - train["attack_flag"].to_numpy(), 1 - hard["attack_flag"].to_numpy()
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, verbosity=0, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=100, random_seed=42, verbose=0, allow_writing_files=False),
    }
    rows = []
    for name in a.models.split(","):
        pred = deterministic(models[name].fit(train[FEATURES].values, ytr)).predict(hard[FEATURES].values).ravel().astype(int)
        rows.append({"model": name, "accuracy": accuracy_score(yte, pred),
                     "f1_attack": f1_score(yte, pred, pos_label=0),
                     "precision_attack": precision_score(yte, pred, pos_label=0),
                     "recall_attack": recall_score(yte, pred, pos_label=0), "f1_normal": f1_score(yte, pred, pos_label=1),
                     "n_train": len(train), "n_test": len(hard)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "transfer.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
