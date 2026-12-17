#!/usr/bin/env python3
"""Flow table of the `original` version, built from the per-scenario files that still carry addresses and ports
(EXP01; reused by EXP03, EXP04, EXP05, EXP12).

    python3 analysis/flows.py --out results/<run>/flows.parquet

One row per (scenario_id, flow_id): protocol, src/dst ip and port, direction, label, first window, number of
windows. The released `original` file has no addresses or ports (docs/data_and_generator.md §1); the per-scenario
files join to it on (scenario_id, flow_id, window_start). The join is checked: every flow-window of `original`
must be found, and the counts must match.

direction: forward = to a server port (5000 TCP, 6000 attack UDP, 7000 benign UDP); reverse = from server port
5000 (the server->client ACK flows of each TCP connection, G6).
"""
import argparse, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, load

# Per-scenario outputs of the released NS3-DDoSBench grids (regenerate with NS3-DDoSBench's generator/run_benchmark.py,
# see README.md "Data"); folder set by NSB_PER_SCENARIO, default data/per_scenario/.
PER_SCENARIO_ROOT = os.environ.get("NSB_PER_SCENARIO", os.path.join(REPO, "data/per_scenario"))
PER_SCENARIO = [os.path.join(PER_SCENARIO_ROOT, d) for d in
                ("performance_medium_overnight_benchmark", "performance_highbot_overnight_benchmark")]
COLS = ["scenario_id", "flow_id", "protocol", "src_ip", "dst_ip", "src_port", "dst_port", "window_start",
        "attack_flag"]
SERVER_PORTS = {5000, 6000, 7000}


def per_file(path):
    t = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=COLS)).to_pandas()
    g = t.groupby("flow_id", sort=True)
    f = g.agg(scenario_id=("scenario_id", "first"), protocol=("protocol", "first"), src_ip=("src_ip", "first"),
              dst_ip=("dst_ip", "first"), src_port=("src_port", "first"), dst_port=("dst_port", "first"),
              attack_flag=("attack_flag", "first"), first_window=("window_start", "min"),
              last_window=("window_start", "max"), n_windows=("window_start", "size")).reset_index()
    assert (g[["protocol", "src_ip", "dst_ip", "src_port", "dst_port", "attack_flag"]].nunique() == 1).all().all(), path
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(sum((glob.glob(os.path.join(d, "*_hybrid_windows.csv")) for d in PER_SCENARIO), []))
    assert len(files) == 864, len(files)
    with ProcessPoolExecutor(8) as ex:
        flows = pd.concat(list(ex.map(per_file, files, chunksize=8)), ignore_index=True)
    flows["direction"] = np.where(flows.dst_port.isin(SERVER_PORTS), "forward",
                                  np.where(flows.src_port == 5000, "reverse", "other"))
    flows["cls"] = np.select([flows.attack_flag == 1, flows.protocol == "UDP", flows.direction == "forward"],
                             ["attack", "benign_udp", "benign_tcp_fwd"], "benign_tcp_rev")
    # join check against the released file: same flows, same number of windows
    o = load("original", ["scenario_id", "flow_id", "window_start", "attack_flag"])
    o["scenario_id"] = o["scenario_id"].astype(str)
    og = o.groupby(["scenario_id", "flow_id"], observed=True).agg(n=("window_start", "size"),
                                                                 y=("attack_flag", "first")).reset_index()
    m = flows.merge(og, on=["scenario_id", "flow_id"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts()
    assert (m["n"] == m["n_windows"]).all() and (m["y"] == m["attack_flag"]).all()
    assert flows.n_windows.sum() == len(o) == 5_270_508, (flows.n_windows.sum(), len(o))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    flows.to_parquet(a.out, index=False)
    print(f"{len(flows):,} flows from {len(files)} files, {flows.n_windows.sum():,} flow-windows; join with "
          f"`original` complete")
    print(flows.groupby(["cls", "direction"]).size().to_string())


if __name__ == "__main__":
    main()
