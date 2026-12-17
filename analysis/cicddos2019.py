#!/usr/bin/env python3
"""EXP09b: the framework on CIC-DDoS2019 (experiments/EXP09b_cicddos2019.md; data: docs/data_cicddos2019.md).

    python3 -I analysis/cicddos2019.py --out results/<run> [--parts convert,sample] [--chunk 200000] [--cap 50000]

The archives are untrusted, read-only input: never extracted, never executed; each CSV member is streamed from its
zip (zipfile + pandas.read_csv(chunksize)) and written as one parquet file per member to data/cicddos2019/parquet/
(git-ignored; a member already written with its .done marker is skipped, so the step resumes).
Columns: names stripped of the leading space; dropped: `Unnamed: 0` (saved index), `Flow ID` (identifier, a
string per flow), `Fwd Header Length.1` (duplicate), `SimillarHTTP` (string); kept for the audit only: Source IP,
Destination IP, Source Port, Destination Port, Protocol, Timestamp; Label from the `Label` column (never file names).
Numeric features as float32 (pandas float parsing; NaN and infinities kept and counted).
Parts
  convert  -> convert_log.csv (member, rows, chunks, seconds, inf and NaN counts, peak RSS MB),
              label_counts.csv (day, member, label, rows)
  sample   all BENIGN records and, per day and attack label, a uniform random sample of about `cap` records
           (Bernoulli per row with p = min(1, cap / count), numpy seed 42, read one row group at a time)
           -> data/cicddos2019/sample.parquet, sample_counts.csv
"""
import argparse, io, os, sys, time, zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RAW = os.path.join(REPO, "data/cicddos2019/raw")
PARQ = os.path.join(REPO, "data/cicddos2019/parquet")
ARCHIVES = {"01-12": "CSV-01-12.zip", "03-11": "CSV-03-11.zip"}
DROP = {"Unnamed: 0", "Flow ID", "Fwd Header Length.1", "SimillarHTTP"}
TEXT = ["Source IP", "Destination IP", "Timestamp", "Label"]
INTS = ["Source Port", "Destination Port", "Protocol", "Inbound"]
ID_COLUMNS = ["Source IP", "Destination IP", "Source Port", "Destination Port", "Protocol", "Timestamp"]


def peak_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def members(day):
    z = zipfile.ZipFile(os.path.join(RAW, ARCHIVES[day]))
    return z, [i.filename for i in z.infolist() if i.filename.endswith(".csv") and not os.path.basename(i.filename).startswith(".~lock")]


def convert(a):
    PARQ = a.parquet_dir
    os.makedirs(PARQ, exist_ok=True)
    log, labels = [], []
    for day in ARCHIVES:
        z, names = members(day)
        for name in names:
            stem = f"{day}_{os.path.basename(name)[:-4]}"
            dst, done = os.path.join(PARQ, stem + ".parquet"), os.path.join(PARQ, stem + ".done")
            if os.path.exists(done):
                print("skip (done)", stem, flush=True)
                continue
            t0 = time.time()
            with z.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                header = [h.strip() for h in text.readline().rstrip("\r\n").split(",")]
                assert len(header) == 88 and header[-1] == "Label", (stem, len(header))
                keep = [h for h in header if h not in DROP]
                numeric = [h for h in keep if h not in TEXT + INTS]
                # numbers parsed by pandas' C parser as float64 ("Infinity" -> inf, empty/NaN -> NaN), then float32
                reader = pd.read_csv(text, header=None, names=header, usecols=keep, chunksize=a.chunk,
                                     dtype={c: str for c in TEXT} | {c: np.float64 for c in numeric + INTS})
                writer, rows, chunks, nonfinite, coerced, lab = None, 0, 0, 0, 0, {}
                for ch in reader:
                    if a.max_chunks and chunks >= a.max_chunks:
                        break
                    out = {}
                    for c in TEXT:
                        out[c] = ch[c].str.strip()
                    for c in INTS:
                        v = ch[c]
                        coerced += int(v.isna().sum()); out[c] = v.fillna(-1).astype(np.int64)
                    for c in numeric:
                        v = ch[c].astype(np.float32)   # float32 overflow (|x| > 3.4e38) would become inf: counted
                        coerced += int(v.isna().sum())
                        nonfinite += int(np.isinf(v).sum())
                        out[c] = v
                    df = pd.DataFrame(out)[keep]
                    for k, n in df["Label"].value_counts().items():
                        lab[k] = lab.get(k, 0) + int(n)
                    t = pa.Table.from_pandas(df, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(dst, t.schema, compression="zstd")
                    writer.write_table(t)
                    rows += len(df); chunks += 1
                    del ch, df, t, out
                writer.close()
            open(done, "w").write(f"{rows}\n")
            log.append({"day": day, "member": name, "rows": rows, "chunks": chunks, "seconds": round(time.time() - t0, 1),
                        "inf_values": nonfinite, "nan_values": coerced, "peak_rss_mb": round(peak_mb(), 1),
                        "parquet_mb": round(os.path.getsize(dst) / 2**20, 1)})
            labels += [{"day": day, "member": name, "label": k, "rows": n} for k, n in sorted(lab.items())]
            print(log[-1], flush=True)
            pd.DataFrame(log).to_csv(os.path.join(a.out, "convert_log.csv"), index=False)
            pd.DataFrame(labels).to_csv(os.path.join(a.out, "label_counts.csv"), index=False)


def sample(a):
    PARQ = a.parquet_dir
    rng = np.random.default_rng(42)
    files = sorted(f for f in os.listdir(PARQ) if f.endswith(".parquet"))
    counts = {}
    for f in files:   # label counts per day, from the parquet (also covers members converted in an earlier run)
        lab = pq.read_table(os.path.join(PARQ, f), columns=["Label"]).column(0).to_pandas().value_counts()
        for k, n in lab.items():
            counts[(f[:5], k)] = counts.get((f[:5], k), 0) + int(n)
    parts = []
    for f in files:
        day, pf = f[:5], pq.ParquetFile(os.path.join(PARQ, f))
        for i in range(pf.num_row_groups):
            g = pf.read_row_group(i).to_pandas()
            p = np.array([1.0 if l == "BENIGN" else min(1.0, a.cap / counts[(day, l)]) for l in g["Label"]])
            g = g[rng.random(len(g)) < p]
            g.insert(0, "day", day); g.insert(1, "member", f[6:-8])
            parts.append(g)
    s = pd.concat(parts, ignore_index=True)
    s.to_parquet(os.path.join(os.path.dirname(PARQ.rstrip("/")), "sample.parquet"), index=False)
    c = s.groupby(["day", "Label"]).size().rename("sampled").reset_index()
    c["available"] = [counts[(d, l)] for d, l in zip(c.day, c.Label)]
    c.to_csv(os.path.join(a.out, "sample_counts.csv"), index=False)
    print(c.to_string(index=False), f"\nsample: {len(s):,} records, peak RSS {peak_mb():.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--parts", default="convert,sample")
    ap.add_argument("--chunk", type=int, default=200_000); ap.add_argument("--cap", type=int, default=50_000)
    ap.add_argument("--parquet-dir", default=PARQ, help="smoke tests: write the parquet elsewhere (sample.parquet beside it)")
    ap.add_argument("--max-chunks", type=int, default=0, help="smoke tests: stop each member after this many chunks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if "convert" in a.parts:
        convert(a)
    if "sample" in a.parts:
        sample(a)


if __name__ == "__main__":
    main()
