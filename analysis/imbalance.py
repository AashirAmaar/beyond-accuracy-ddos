#!/usr/bin/env python3
"""EXP03: how the 23.4:1 record imbalance of `original` arises (experiments/EXP03_imbalance.md).

    python3 analysis/imbalance.py --flows results/<EXP01 run>/flows.parquet --out results/<run>

A record is one flow in one 1-s window. Counts per configuration cell (n_tcp x n_attackers) and class
(attack, benign UDP, benign TCP forward, benign TCP reverse = server->client ACK flows):
counts_by_config.csv   records, flows, bytes sent (sum of tx_bytes_window), active records (tx_bytes_window > 0)
ratios_by_config.csv   attack:benign in records, flows, bytes and active records; flow ratio expected from the design,
                       N_udp / (2 (n_tcp + min(n_tcp, 3)) + 3)
zero_traffic.csv       share of attack records with tx_bytes_window = 0, by attack type and duration
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load

CELL = ["n_tcp", "n_attackers"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    o = load("original", ["scenario_id", "flow_id", "n_tcp", "n_attackers", "attack_type", "attack_duration",
                          "tx_bytes_window", "attack_flag"])
    o["scenario_id"] = o["scenario_id"].astype(str)
    f = pd.read_parquet(a.flows, columns=["scenario_id", "flow_id", "cls"])
    o = o.merge(f, on=["scenario_id", "flow_id"], how="left", validate="many_to_one")
    assert o.cls.notna().all() and ((o.cls == "attack") == (o.attack_flag == 1)).all()
    o["active"] = o.tx_bytes_window > 0
    rows = []
    for keys, d in [((("all", "all"),), o)] + [((k,), d) for k, d in o.groupby(CELL)]:
        nt, na = keys[0]
        for cls, c in d.groupby("cls"):
            rows.append({"n_tcp": nt, "n_attackers": na, "cls": cls, "records": len(c),
                         "flows": c[["scenario_id", "flow_id"]].drop_duplicates().shape[0],
                         "bytes_sent": int(c.tx_bytes_window.sum()), "active_records": int(c.active.sum()),
                         "scenarios": c.scenario_id.nunique()})
    counts = pd.DataFrame(rows)
    counts.to_csv(os.path.join(a.out, "counts_by_config.csv"), index=False)
    piv = counts.assign(benign=np.where(counts.cls == "attack", "attack", "benign")) \
        .groupby(["n_tcp", "n_attackers", "benign"])[["records", "flows", "bytes_sent", "active_records"]].sum().unstack()
    r = pd.DataFrame({m: piv[(m, "attack")] / piv[(m, "benign")] for m in ["records", "flows", "bytes_sent",
                                                                           "active_records"]}).add_prefix("ratio_")
    r = r.join(pd.DataFrame({"attack_records": piv[("records", "attack")], "benign_records": piv[("records", "benign")]}))
    r = r.reset_index()
    cell = r.n_tcp != "all"
    nt = pd.to_numeric(r.n_tcp, errors="coerce"); na = pd.to_numeric(r.n_attackers, errors="coerce")
    r["expected_ratio_flows"] = np.where(cell, na / (2 * (nt + np.minimum(nt, 3)) + 3), np.nan)
    r.to_csv(os.path.join(a.out, "ratios_by_config.csv"), index=False)
    print(r.round(3).to_string(index=False))
    z = o[o.cls == "attack"].groupby(["attack_type", "attack_duration"], observed=True)["active"] \
        .agg(attack_records="size", active="sum").reset_index()
    z["zero_traffic_share"] = 1 - z.active / z.attack_records
    tot = o[o.cls == "attack"].active
    z.loc[len(z)] = ["all", "all", len(tot), int(tot.sum()), 1 - tot.mean()]
    z.to_csv(os.path.join(a.out, "zero_traffic.csv"), index=False)
    print(z.round(4).to_string(index=False))
    print(counts[counts.n_tcp == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
