"""Smoke test (not citable): official Sec-CDAN (external/sec-cdan, MIT) on CPU with tiny synthetic data in its input
format (per biflow, first 20 packets x PL, IAT, DIR, WIN, FLG, TTL; FEAT_PAD = 20 - packets present; binary label). Checks that training, adaptation and
evaluation run; the numbers mean nothing. Usage: seccdan_smoke.py <workdir>"""
import os, runpy, sys
import numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "external/sec-cdan/src")
work = os.path.abspath(sys.argv[1]); os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(0)
def fake(n, shift):
    rows = []
    for i in range(n):
        y = i % 2; k = rng.integers(3, 21)
        rows.append(dict(PL=list(rng.integers(0, 1460, k) * (1 + y)), IAT=list(rng.exponential(1e4 * (1 + shift), k)),
                         DIR=list(rng.integers(0, 2, k)), WIN=list(rng.integers(0, 65535, k)), FLG=list(rng.integers(0, 32, k)),
                         TTL=list(np.full(k, 64 - shift)), FEAT_PAD=int(20 - k), **{"LABEL-bin": "attack" if y else "benign"}))
    return pd.DataFrame(rows)
for name, shift in (("smoke_src", 0), ("smoke_trg", 3)):
    os.makedirs(os.path.join(work, name), exist_ok=True); fake(600, shift).to_parquet(os.path.join(work, name, "d.parquet"))
os.chdir(SRC); sys.path.insert(0, SRC)
from data.dataset_config import dataset_config
for name in ("smoke_src", "smoke_trg"):
    dataset_config[name] = {"path": os.path.join(work, name, "d.parquet"), "label_column": "LABEL-bin"}
sys.argv = ["main.py", "--approach", "sec_cdan", "--src-dataset", "smoke_src", "--trg-dataset", "smoke_trg",
            "--max-epochs", "2", "--adapt-epochs", "2", "--log-dir", os.path.join(work, "logs"), "--seed", "0", "--n-tasks", "2"]
runpy.run_path("main.py", run_name="__main__")
print("SEC-CDAN SMOKE OK")
