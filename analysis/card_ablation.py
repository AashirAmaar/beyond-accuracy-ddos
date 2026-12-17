#!/usr/bin/env python3
"""D19: what bytes add to CARD, and their shortcut risk (packets mode = CARD in 1B; bytes mode = ablation).

    python3 analysis/card_ablation.py --bins <dir of bins100> --sim <dir of window files> --ids <ids.txt> --out <dir>

For each scenario, CARD's online inputs (analysis/card_online.py) are computed in both modes from the same 100-ms
counters. Labels (activity-aware, D17): a host-pair flow-bin is attack when its source is an attacker address of the
scenario (window file roles); classes attack / benign_tcp / benign_udp (protocol of the flow). Two outputs:

  separability.csv   per mode and current-bin feature (share, rate, rho, beta, gamma, and the t = H-1 step of every
                     sequence channel): AUC attack vs benign_tcp and attack vs benign_udp, pooled over scenarios
                     (orientation-free: max(AUC, 1 - AUC)). What bytes add = features that exist only in bytes mode
                     (rho, c0, c2) and the change of the shared ones.
  lookup.csv         shortcut risk: held-out-scenario value lookup (as EXP09a): train = all other scenarios; a test
                     flow-bin is called attack when its exact value never occurs among benign training flow-bins of
                     the same protocol; balanced accuracy per mode and load-derived column (rate, share, c0, c1, c2
                     at the current step, rho).

Pilot runs are smoke tests (results/dev, not citable); the D19 numbers come from dev (EXP16), and the trained-model
ablation (same detector, packets vs bytes inputs) is part of EXP16's plan.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import card_online as CO  # noqa: E402
import nsb2p_pcap as P  # noqa: E402
import sealed_guard  # noqa: E402

LOOKUP = ["rate", "share", "rho", "seq_c0_t19", "seq_c1_t19", "seq_c2_t19"]


def labelled(bins_dir, sim_dir, sid, mode, view="gateway"):
    b = pd.read_parquet(sealed_guard.check(os.path.join(bins_dir, f"{sid}_{view}_bins100.parquet")))
    role, *_ = P.roles(sealed_guard.check(os.path.join(sim_dir, f"{sid}_hybrid_windows.csv")))
    server = P.ip_str([ip for ip, r in role.items() if r == "server"][0])
    f, _, _ = CO.run(b, server, mode)
    att = {P.ip_str(ip) for ip, r in role.items() if r == "attacker"}
    f["y"] = f.src.isin(att).astype(int)
    f["cls"] = np.where(f.y == 1, "attack", np.where(f.proto == 6, "benign_tcp", "benign_udp"))
    f["scenario_id"] = sid
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", required=True); ap.add_argument("--sim", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    sep, look = [], []
    for mode in ("packets", "bytes"):
        d = pd.concat([labelled(a.bins, a.sim, s, mode) for s in ids], ignore_index=True)
        feats = ["share", "rate", "beta", "gamma"] + (["rho"] if mode == "bytes" else []) + \
                [c for c in d.columns if c.startswith("seq_") and c.endswith("_t19")]
        for c in feats:
            row = {"mode": mode, "feature": c}
            for neg in ("benign_tcp", "benign_udp"):
                s = d[d.cls.isin(["attack", neg])]
                if s.cls.nunique() == 2:
                    auc = roc_auc_score(s.y, s[c].fillna(0)); row[f"auc_vs_{neg}"] = max(auc, 1 - auc)
            sep.append(row)
        for c in [c for c in LOOKUP if c in d.columns]:
            yt, yp = [], []
            for sid in ids:
                tr, te = d[d.scenario_id != sid], d[d.scenario_id == sid]
                for proto, g in te.groupby("proto"):
                    seen = set(np.round(tr[(tr.y == 0) & (tr.proto == proto)][c].values, 9))
                    yp += [int(v not in seen) for v in np.round(g[c].values, 9)]; yt += g.y.tolist()
            look.append({"mode": mode, "column": c, "lookup_ba": balanced_accuracy_score(yt, yp), "n": len(yt)})
    pd.DataFrame(sep).to_csv(os.path.join(a.out, "separability.csv"), index=False)
    pd.DataFrame(look).to_csv(os.path.join(a.out, "lookup.csv"), index=False)
    print(pd.DataFrame(look).round(3).to_string(index=False))
    s = pd.DataFrame(sep).pivot(index="feature", columns="mode", values=["auc_vs_benign_tcp", "auc_vs_benign_udp"]).round(3)
    print(s.to_string())


if __name__ == "__main__":
    main()
