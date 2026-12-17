#!/usr/bin/env python3
"""EXP08: build the v2 dataset from a finished v2 generation run (experiments/EXP08_v2_dataset.md §2.4).

    python3 analysis/build_v2.py --gen results/<v2 generation run> --out results/<run>

Reads every sim/<scenario>_hybrid_windows.csv and _summary.csv of the generation run, checks completeness and the
grid's invariants, and writes
  data/v2/v2.parquet       all records (git-ignored; common.SOURCES["v2"]); text columns as categoricals
  data/v2/scenarios.csv    one row per scenario (parameters, attack start/stop, transfers, SYN counters)
  data/v2/PROVENANCE.md    generation run, its commit and generator checksum, this build's commit and command
  <out>/build_checks.csv   check, value, pass
  <out>/counts.csv         records and flows by attack kind, class (src_role) and label
Checks: 432 scenarios with both files; every scenario has 14 windows; label = attacker role; cumulative application
bytes <= cumulative received bytes for every forward TCP flow (replaces the pilot's per-window G1 criterion);
attack starts differ between seeds.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, REPO

CATS = ["scenario_id", "attack_rate", "attack_type", "attack_duration", "bandwidth", "delay", "protocol", "src_ip",
        "dst_ip", "phase", "label", "severity", "attack_kind", "src_role"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--data-out", default=os.path.join(DATA, "v2"), help="smoke tests: write the dataset elsewhere")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sim = os.path.join(a.gen, "sim")
    files = sorted(glob.glob(os.path.join(sim, "*_hybrid_windows.csv")))
    summ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(sim, "*_summary.csv")))], ignore_index=True)
    checks = []
    add = lambda n, v, ok: checks.append({"check": n, "value": v, "pass": bool(ok)})
    add("scenarios with records", len(files), len(files) == 432)
    add("scenarios with summary", len(summ), len(summ) == 432)
    parts = []
    for f in files:
        d = pd.read_csv(f)
        for c in CATS:
            d[c] = d[c].astype("category")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for c in CATS:
        df[c] = df[c].astype("category")
    w = df.groupby("scenario_id", observed=True).window_start.nunique()
    add("scenarios with 14 windows", int((w == 14).sum()), (w == 14).all())
    roles = df.groupby(["src_role", "attack_flag"], observed=True).size()
    bad = int(df[(df.src_role == "attacker") & (df.attack_flag == 0)].shape[0] +
              df[(df.src_role.isin(["tcp_client", "voip", "video"])) & (df.attack_flag == 1)].shape[0])
    add("records whose label disagrees with the source role", bad, bad == 0)
    fwd = df[df.src_role == "tcp_client"].sort_values(["scenario_id", "flow_id", "window_start"])
    g = fwd.groupby(["scenario_id", "flow_id"], observed=True)
    viol = int((g.app_rx_bytes_window.cumsum() > g.rx_bytes_window.cumsum()).sum())
    add("G1 cumulative app bytes > cumulative rx bytes (forward TCP records)", viol, viol == 0)
    starts = summ.groupby(summ.scenario_id.str.replace(r"_seed\d+$", "", regex=True)).attack_start.nunique()
    add("configurations whose two seeds have different attack starts", int((starts == 2).sum()), (starts == 2).all())
    pd.DataFrame(checks).to_csv(os.path.join(a.out, "build_checks.csv"), index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    counts = df.groupby(["attack_kind", "src_role", "label"], observed=True).agg(
        records=("flow_id", "size")).reset_index()
    flows = df.drop_duplicates(["scenario_id", "flow_id"]).groupby(["attack_kind", "src_role", "label"], observed=True) \
        .size().rename("flows").reset_index()
    counts.merge(flows, on=["attack_kind", "src_role", "label"]).to_csv(os.path.join(a.out, "counts.csv"), index=False)
    out = a.data_out; os.makedirs(out, exist_ok=True)
    df.to_parquet(os.path.join(out, "v2.parquet"), index=False)
    summ.to_csv(os.path.join(out, "scenarios.csv"), index=False)
    gen_info = json.load(open(os.path.join(a.gen, "run_info.json")))
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(out, "PROVENANCE.md"), "w") as f:
        f.write(f"# v2 dataset provenance\n\n- generation run: `{os.path.relpath(a.gen, REPO)}` at commit "
                f"`{gen_info['git_commit']}` (dirty: {gen_info['git_dirty']})\n- generator: see `generator.txt` in "
                f"that run\n" + "".join(f"  - {l}" for l in open(os.path.join(a.gen, 'generator.txt'))) +
                f"- build: `analysis/build_v2.py` at commit `{commit}`, output run `{os.path.relpath(a.out, REPO)}`\n"
                f"- records: {len(df):,}; scenarios: {df.scenario_id.nunique()}\n")
    print(f"v2: {len(df):,} records, {df.scenario_id.nunique()} scenarios -> {out}")
    if not all(c["pass"] for c in checks):
        sys.exit("some build checks failed (build_checks.csv)")


if __name__ == "__main__":
    main()
