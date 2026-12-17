"""Smoke test (not citable): official Kitsune (external/kitsune, MIT) on an NSB-2P pilot capture.
Usage: kitsune_smoke.py <pcap> <limit>. Feature mapper grace 5,000 packets, detector grace 50,000; prints RMSE stats."""
import os, sys, time
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "external/kitsune"))
from Kitsune import Kitsune
path, limit = sys.argv[1], int(sys.argv[2])
K = Kitsune(path, limit, max_autoencoder_size=10, FM_grace_period=5000, AD_grace_period=50000)
t0 = time.time(); rmse = []
while True:
    r = K.proc_next_packet()
    if r == -1: break
    rmse.append(r)
dt = time.time() - t0; ex = np.array(rmse[55000:])
print(f"packets {len(rmse)}  wall {dt:.0f}s  {len(rmse)/dt:.0f} pkt/s  executed {len(ex)}  RMSE median {np.median(ex):.4f} p99 {np.percentile(ex,99):.4f}")
