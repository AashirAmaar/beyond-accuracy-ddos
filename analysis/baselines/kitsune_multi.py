#!/usr/bin/env python3
"""EXP17: official Kitsune (external/kitsune, 7c8ea51) with several KitNET sizes on one feature pass (Kitsune env).

    external/kitsune/.venv/bin/python analysis/baselines/kitsune_multi.py <tsv> <out.npz> --max-ae 3 5 10 --server 10.2.1.2

Kitsune.proc_next_packet = FeatureExtractor.get_next_vector() then KitNET.process(x). The feature extractor does not
depend on the KitNET settings, so one extractor pass feeds one official KitNET per max-autoencoder size (each with
the D15 grace periods of the adapter's JSON, learning rate 0.1, hidden ratio 0.75: Kitsune's defaults). Per KitNET the
output is reduced to the unit elements of CRITERIA A.4: max RMSE over the packets from each host to the server per
1-s window k >= 2 (RMSE is 0 during the grace periods). Writes src (uint32), win, rmse[n_elements, n_sizes], sizes,
packets, wall_s.
"""
import argparse, json, os, sys, time
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "external/kitsune")); sys.path.insert(0, os.path.join(REPO, "analysis"))
import sealed_guard  # noqa: E402
from FeatureExtractor import FE  # noqa: E402
from KitNET.KitNET import KitNET  # noqa: E402


def ip_int(s):
    p = s.split(".")
    return (int(p[0]) << 24) | (int(p[1]) << 16) | (int(p[2]) << 8) | int(p[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv"); ap.add_argument("out"); ap.add_argument("--max-ae", type=int, nargs="+", required=True)
    ap.add_argument("--server", default="10.2.1.2")
    a = ap.parse_args()
    sealed_guard.check(a.tsv)
    info = json.load(open(a.tsv[:-4] + ".json"))
    fe = FE(a.tsv, info["packets"])
    nets = [KitNET(fe.get_num_features(), m, info["FM_grace_period"], info["AD_grace_period"], 0.1, 0.75) for m in a.max_ae]
    t0 = time.time(); R = np.empty((info["packets"] + 1, len(nets)), np.float64); k = 0   # preallocated (2026-11-30:
    while True:                                                    # the list of lists exceeded 3 GB at ~3M packets)
        x = fe.get_next_vector()
        if len(x) == 0: break
        R[k] = [n.process(x) for n in nets]; k += 1
    wall = time.time() - t0
    R = R[:k]
    # packet metadata in TSV order (same order the extractor read): time, ip.src, ip.dst
    ts, src, dst = [], [], []
    with open(a.tsv) as f:
        next(f)
        for line in f:
            c = line.split("\t"); ts.append(float(c[0])); src.append(c[4]); dst.append(c[5])
    assert len(ts) == len(R), (len(ts), len(R))
    ts = np.array(ts); win = np.floor(ts).astype(np.int64)
    srv = np.array([d == a.server for d in dst]); ok = srv & (win >= 2)
    s_int = np.array([ip_int(s) if s else 0 for s in np.array(src)[ok]], np.int64)
    key = s_int * 64 + win[ok]
    order = np.argsort(key, kind="stable"); key = key[order]; Rk = R[ok][order]
    u, start = np.unique(key, return_index=True)
    mx = np.maximum.reduceat(Rk, start, axis=0) if len(u) else np.zeros((0, len(nets)))
    np.savez_compressed(a.out, src=(u // 64).astype(np.uint32), win=(u % 64).astype(np.int16), rmse=mx.astype(np.float32),
                        sizes=np.array(a.max_ae), packets=len(R), wall_s=wall)
    print(f"{os.path.basename(a.tsv)}: {len(R)} packets, {wall:.0f} s, {len(R) / max(wall, 1e-9):.0f} packets/s, sizes {a.max_ae}", flush=True)


if __name__ == "__main__":
    main()
