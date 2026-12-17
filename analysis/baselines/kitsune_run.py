#!/usr/bin/env python3
"""Run official Kitsune (external/kitsune, 7c8ea51) on one TSV written by kitsune_adapter.py (Kitsune environment:
external/kitsune/.venv). Grace periods from the adapter's JSON (decision D15: packets before t = 2.0 s; FM 10%,
AD the rest). Writes <out>.npz: per-packet RMSE (0 during the grace periods), timestamps, and wall time; packets/s
is Kitsune's own throughput (feature extraction + autoencoders), reported for decision D20.

    external/kitsune/.venv/bin/python analysis/baselines/kitsune_run.py <tsv> <out_prefix> [--max-ae 10]
"""
import argparse, json, os, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "external/kitsune")); sys.path.insert(0, os.path.join(REPO, "analysis"))
import sealed_guard  # noqa: E402
from Kitsune import Kitsune  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv"); ap.add_argument("out"); ap.add_argument("--max-ae", type=int, default=10)
    a = ap.parse_args()
    sealed_guard.check(a.tsv)
    info = json.load(open(a.tsv[:-4] + ".json"))
    assert info["FM_grace_period"] > 0 and info["AD_grace_period"] > 0, info
    K = Kitsune(a.tsv, info["packets"], max_autoencoder_size=a.max_ae, FM_grace_period=info["FM_grace_period"],
                AD_grace_period=info["AD_grace_period"])
    t0 = time.time(); rmse = []
    while True:
        r = K.proc_next_packet()
        if r == -1: break
        rmse.append(r)
    wall = time.time() - t0
    np.savez_compressed(a.out + ".npz", rmse=np.array(rmse, np.float64), wall_s=wall, info=json.dumps(info))
    print(f"{os.path.basename(a.tsv)}: {len(rmse)} packets, {wall:.0f} s, {len(rmse) / wall:.0f} packets/s, "
          f"grace {info['FM_grace_period']}+{info['AD_grace_period']}")


if __name__ == "__main__":
    main()
