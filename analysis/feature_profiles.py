#!/usr/bin/env python3
"""EXP05: feature profiles by class, window position and domain (experiments/EXP05_feature_profiles.md).

    python3 analysis/feature_profiles.py --flows <EXP01 flows.parquet> --out results/<run> [--domains original,hard_udp]

Analogue of the exemplar's Fig. 4 (mean of each feature at each packet position, benign vs malicious, per dataset):
the S3 behaviour features at each window position 0-8, per class (attack UDP, benign UDP, benign TCP forward,
benign TCP reverse = server->client ACK flows) and domain. A flow absent from a window is missing, not zero;
share_present (= the exemplar's PAD ratio, inverted) is the share of the class's flows present in that window.
profile_by_window.csv  domain, cls, window_start, feature, n_present, share_present, mean, q25, q50, q75
ecdf.csv               domain, cls, feature, quantile (0..1 by 0.01), value
distinct_values.csv    domain, cls, feature, n_distinct
heldout_profiles.csv   `original`, N_udp <= 300 (train levels) vs >= 1000 (held-out levels): cls, feature, mean, q50
Delay, jitter and loss are cumulative since flow start in both released versions (G3, EXP01 part B).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BEHAVIOUR, load

KEYS = ["scenario_id", "flow_id"]
QS = np.round(np.arange(0, 1.0001, 0.01), 2)


def with_class(domain, flows):
    cols = KEYS + ["window_start", "n_attackers", "attack_flag", "protocol"] + BEHAVIOUR
    if domain == "original":
        d = load(domain, cols)
        d["scenario_id"] = d["scenario_id"].astype(str)
        return d.merge(flows, on=KEYS, how="left", validate="many_to_one")
    d = load(domain, cols + ["src_port", "dst_port"])          # hard_udp keeps ports
    fwd = d.dst_port.isin([5000, 6000, 7000])
    d["cls"] = np.select([d.attack_flag == 1, d.protocol == "UDP", fwd], ["attack", "benign_udp", "benign_tcp_fwd"],
                         "benign_tcp_rev")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--domains", default="original,hard_udp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    flows = pd.read_parquet(a.flows, columns=KEYS + ["cls"])
    prof, ecdf, distinct, held = [], [], [], []
    for dom in a.domains.split(","):
        d = with_class(dom, flows)
        assert d.cls.notna().all()
        d["cls"] = d["cls"].astype("category")          # keeps the 42M-row long format small
        nflows = d.drop_duplicates(KEYS).groupby("cls", observed=True).size()
        for f in BEHAVIOUR:                       # one feature at a time: peak memory stays near the frame itself
            g = d.groupby(["cls", "window_start"], observed=False)[f]   # keeps absent class-window cells (n_present 0)
            p = g.agg(n_present="size", mean="mean").join(g.quantile([.25, .5, .75]).unstack()
                                                          .rename(columns={.25: "q25", .5: "q50", .75: "q75"})).reset_index()
            p["share_present"] = p.n_present / p.cls.map(nflows).astype(float)
            prof.append(p.assign(domain=dom, feature=f))
            gc = d.groupby("cls", observed=True)[f]
            e = gc.quantile(QS).rename("value").reset_index().rename(columns={"level_1": "quantile"})
            ecdf.append(e.assign(domain=dom, feature=f))
            distinct.append(gc.nunique().rename("n_distinct").reset_index().assign(domain=dom, feature=f))
            if dom == "original":
                lvl = np.where(d.n_attackers <= 300, "train_le300", "heldout_ge1000")
                held.append(d.groupby([lvl, "cls"], observed=True)[f].agg(["mean", "median"]).reset_index()
                            .rename(columns={"level_0": "level"}).assign(feature=f))
        del d
        print(f"{dom}: done", flush=True)
    order = ["domain", "cls", "window_start", "feature", "n_present", "share_present", "mean", "q25", "q50", "q75"]
    pd.concat(prof)[order].to_csv(os.path.join(a.out, "profile_by_window.csv"), index=False)
    pd.concat(ecdf)[["domain", "cls", "feature", "quantile", "value"]].to_csv(os.path.join(a.out, "ecdf.csv"), index=False)
    dv = pd.concat(distinct)[["domain", "cls", "feature", "n_distinct"]]
    dv.to_csv(os.path.join(a.out, "distinct_values.csv"), index=False)
    if held:
        pd.concat(held).to_csv(os.path.join(a.out, "heldout_profiles.csv"), index=False)
    print(dv[dv.feature == "tx_bytes_window"].to_string(index=False))
    pr = pd.concat(prof)
    print(pr[(pr.feature == "tx_bytes_window")][["domain", "cls", "window_start", "share_present", "mean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
