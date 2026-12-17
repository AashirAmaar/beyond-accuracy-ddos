#!/usr/bin/env python3
"""RQ3 generalisation boundaries (TABLES "Held-Out Factor Results" and "Operating Envelope").

    python3 analysis/holdout.py --out results/<run> [--models XGBoost,LightGBM] [--setting S4] [--version original]

For every simulation factor f and level v: train on scenarios with f != v, test on f == v (leave-one-level-out;
LOAO = attack_type, LOACO = n_attackers). For ordered factors also low->high (train on the lower half of the
levels, test on each upper level) and high->low (the reverse); the lower half is the first floor(n/2) levels.
Finally each (n_attackers, attack_rate) cell is held out in turn (operating envelope).
Writes holdout.csv: one row per (model, kind, factor, train levels, test level) with attack and benign recall.
"""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import deterministic, features, load_sample, make_model, metrics

ORDERED = {"n_attackers": [100, 300, 1000, 2000, 3000], "attack_rate": ["500Kbps", "1Mbps", "2Mbps"],
           "packet_size": [64, 512, 1024], "attack_duration": ["short", "long"], "n_tcp": [5, 20]}
UNORDERED = {"attack_type": ["bursty", "constant", "mixed"]}


def jobs():
    """(kind, factor, train mask fn, test mask fn, train label, test label)"""
    for f, levels in {**ORDERED, **UNORDERED}.items():
        for v in levels:
            yield "leave_one_out", f, (lambda d, f=f, v=v: d[f] != v), (lambda d, f=f, v=v: d[f] == v), f"!= {v}", str(v)
    for f, levels in ORDERED.items():
        lo, hi = levels[: len(levels) // 2], levels[len(levels) // 2:]
        for kind, train, tests in (("low_to_high", lo, hi), ("high_to_low", hi, lo)):
            for v in tests:
                yield (kind, f, (lambda d, f=f, t=train: d[f].isin(t)), (lambda d, f=f, v=v: d[f] == v),
                       "in " + ",".join(map(str, train)), str(v))
    for n in ORDERED["n_attackers"]:
        for r in ORDERED["attack_rate"]:
            cell = lambda d, n=n, r=r: (d["n_attackers"] == n) & (d["attack_rate"] == r)
            yield "envelope", "n_attackers x attack_rate", (lambda d, c=cell: ~c(d)), cell, "other cells", f"{n}|{r}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="XGBoost,LightGBM")
    ap.add_argument("--setting", default="S4")
    ap.add_argument("--version", default="original")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load_sample(a.version)
    X = features(df, a.setting)
    rows = []
    for kind, factor, trm, tem, tr_label, te_label in jobs():
        tr, te = trm(df).to_numpy(), tem(df).to_numpy()
        for model in a.models.split(","):
            pred = deterministic(make_model(model).fit(X[tr], df["y"][tr])).predict(X[te])
            m = metrics(df[te], pred)
            rows.append({"model": model, "setting": a.setting, "version": a.version, "kind": kind, "factor": factor,
                         "train": tr_label, "test": te_label, "n_train": int(tr.sum()), **m})
            print(f"{model:8s} {kind:13s} {factor:26s} train {tr_label:22s} test {te_label:12s} "
                  f"attack recall {m['recall']:.3f}  benign recall {m['benign_recall']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "holdout.csv"), index=False)


if __name__ == "__main__":
    main()
