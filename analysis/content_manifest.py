#!/usr/bin/env python3
"""Content manifest of a regenerable cache before it is deleted (author decision 2026-12-01, disk cleanup).

    python3 analysis/content_manifest.py write  DIR [--glob '*.npz'] [--out DIR/CONTENT_SHA256.tsv]
    python3 analysis/content_manifest.py verify MANIFEST DIR2      # DIR2 holds regenerated files (all or some)

The hash is over the decoded contents, not the file bytes: np.savez stores zip timestamps and parquet stores writer
metadata, so byte checksums of an exact regeneration differ. For .npz: sha256 over (name, dtype, shape, C-order bytes)
of every array, names sorted. For .parquet: sha256 over the arrow schema and pandas.util.hash_pandas_object (rows in
order, no index) of each column, read one row group at a time. Other files: sha256 of the bytes.
"""
import argparse, glob, hashlib, os, sys
import numpy as np


def content_hash(path):
    h = hashlib.sha256()
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            for k in sorted(z.files):
                a = np.ascontiguousarray(z[k])
                h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode()); h.update(a.tobytes())
    elif path.endswith(".parquet"):           # one column of one row group at a time (a 1.4 GB file exceeded 6 GB whole)
        import pandas as pd, pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        h.update(str(pf.schema_arrow).encode())
        for c in pf.schema_arrow.names:
            for g in range(pf.num_row_groups):
                col = pf.read_row_group(g, columns=[c]).column(0)
                try:
                    h.update(pd.util.hash_pandas_object(col.to_pandas(), index=False).to_numpy().tobytes())
                except TypeError:     # list-valued column (Sec-CDAN biflows, EXP19): its values in order, as text
                    h.update(repr(col.to_pylist()).encode())
    else:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("write"); w.add_argument("dir"); w.add_argument("--glob", default="*"); w.add_argument("--out")
    v = sp.add_parser("verify"); v.add_argument("manifest"); v.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "write":
        files = sorted(f for f in glob.glob(os.path.join(a.dir, "**", a.glob), recursive=True) if os.path.isfile(f))
        out = a.out or os.path.join(a.dir, "CONTENT_SHA256.tsv")
        with open(out + ".tmp", "w") as f:
            f.write("file\tbytes\tcontent_sha256\n")
            for p in files:
                f.write(f"{os.path.relpath(p, a.dir)}\t{os.path.getsize(p)}\t{content_hash(p)}\n")
        os.replace(out + ".tmp", out)
        print(f"{len(files)} files, {sum(os.path.getsize(p) for p in files) / 1e9:.2f} GB -> {out}")
    else:
        ref = {}
        for line in open(a.manifest).read().splitlines()[1:]:
            f, _, hsh = line.split("\t"); ref[f] = hsh
        ok = bad = 0
        for f, hsh in ref.items():
            p = os.path.join(a.dir, f)
            if not os.path.exists(p): continue
            if content_hash(p) == hsh: ok += 1
            else: bad += 1; print("MISMATCH", f)
        print(f"verified {ok} equal, {bad} different, {len(ref) - ok - bad} not present")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
