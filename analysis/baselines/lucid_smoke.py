"""Smoke test (not citable): official LUCID CNN (external/lucid, Apache-2.0) on CPU with tiny synthetic data in its
preprocessed format (h5: set_x = flows x 10 packets x 11 features, set_y). The packet parser (pyshark) needs tshark and
is tested separately. Usage: lucid_smoke.py <workdir>; then runs lucid_cnn.py --train <workdir>/data -e 2"""
import os, subprocess, sys
import h5py, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
work = os.path.abspath(sys.argv[1]); d = os.path.join(work, "data"); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(0)
for part, n in (("train", 4000), ("val", 1000), ("test", 1000)):
    y = rng.integers(0, 2, n); x = rng.random((n, 10, 11)).astype(np.float32); x[y == 1, :, 0] += 0.5
    with h5py.File(os.path.join(d, f"10t-10n-SMOKE-dataset-{part}.hdf5"), "w") as f:
        f.create_dataset("set_x", data=x); f.create_dataset("set_y", data=y)
r = subprocess.run([sys.executable, os.path.join(REPO, "external/lucid/lucid_cnn.py"), "--train", d, "-e", "2"],
                   cwd=work, capture_output=True, text=True)
print(r.stdout[-1500:]); print(r.stderr[-2500:]); print("rc", r.returncode)
