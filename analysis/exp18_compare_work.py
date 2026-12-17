"""EXP18 proof tool (2026-12-12). Compare two EXP18 work folders file by file: parquet frames exactly (pandas equals), npz arrays exactly, .done json."""
import glob, json, os, sys
import numpy as np, pandas as pd

A, B = sys.argv[1], sys.argv[2]
fa = sorted(os.path.relpath(p, A) for p in glob.glob(f"{A}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith((".card.json", ".lucid.json", ".elem.json")))
fb = sorted(os.path.relpath(p, B) for p in glob.glob(f"{B}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith((".card.json", ".lucid.json", ".elem.json")))
print("same file list:", fa == fb, len(fa), len(fb))
bad = 0
for r in fa:
    if r not in fb: continue
    pa, pb = os.path.join(A, r), os.path.join(B, r)
    if r.endswith(".parquet"):
        ok = pd.read_parquet(pa).equals(pd.read_parquet(pb))
    elif r.endswith(".npz"):
        za, zb = np.load(pa), np.load(pb)
        ok = sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") for k in za.files)
    elif r.endswith(".done"):
        ok = json.load(open(pa)) == json.load(open(pb))
    else:
        ok = open(pa, "rb").read() == open(pb, "rb").read()
    bad += not ok
    print(("OK  " if ok else "DIFF"), r)
print("files differing:", bad)
