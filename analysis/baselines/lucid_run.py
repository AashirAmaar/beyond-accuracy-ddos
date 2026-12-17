#!/usr/bin/env python3
"""EXP17: one LUCID configuration, fit and scored (official LUCID, external/lucid 960ef78; LUCID environment).

    external/lucid/.venv/bin/python analysis/baselines/lucid_run.py --frag <dir> --train <ids> --val <ids>
            --score <name>=<ids> [...] --cfg '<json>' --out <dir> [--threads 8] [--epochs 1000]

Fragments: lucid_adapter.py extract output (<id>.npz, unnormalised, time window 1 s, 10 packets). Normalisation:
LUCID's static_min_max(time_window) and scale_linear_bycolumn / nan_to_num / zero padding as normalize_and_padding
(vectorised here; checked equal on a sample with --check). Model: lucid_cnn.Conv2DModel (kernels, kernel_rows 3,
learning rate, regularization, dropout of the trial) compiled by LUCID (Adam, binary cross-entropy); Keras fit with
batch size of the trial, shuffled, EarlyStopping(val_loss, patience = LUCID's PATIENCE 10) on the validation
fragments, at most --epochs (LUCID default 1000); the weights at the stop are kept, as LUCID's refit does. Seeds:
numpy / TensorFlow 42. Writes <out>/<name>.npz per score list: scenario_id, src, dst, first_ts, last_ts, score
(sigmoid output), plus fit.json (epochs, seconds). Scoring keeps only the written key fields and predicts in slices
of whole batches (EXP18, 2026-12-13; scores identical, proof in results/2026-12-13_EXP18_lucid_scorer_proof/).
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(REPO, "external/lucid"))
import sealed_guard  # noqa: E402


def load(frag, ids, fields=None):
    """Fragments of the scenarios ids: X (float32), keys (only `fields` of them when given; the training and validation
    sets need packets and label only: the full keys take 824 bytes a fragment, two thirds of the memory), tw, n."""
    Xs, K = [], []
    for sid in ids:
        z = np.load(sealed_guard.check(os.path.join(frag, f"{sid}.npz")))
        Xs.append(z["X"].astype(np.float32, copy=False)); k = z["keys"]   # no copy when the file is float32 already
        K.append(np.rec.fromarrays([k[f] for f in fields], names=fields) if fields else k)
        tw = float(z["info"][2]); n = int(z["info"][3])
    X = np.concatenate(Xs) if len(Xs) > 1 else Xs[0]; del Xs           # one id: no concatenated copy
    return X, (np.concatenate(K) if len(K) > 1 else K[0]), tw, n


SCORE_FIELDS = ("scenario_id", "src", "dst", "first_ts", "last_ts")
BATCH = 4096


def score(model, frag, ids, tw, chunk=64 * BATCH):
    """Scores of the fragments of `ids`, the same as model.predict(normalise(X, K, tw), batch_size=4096) on the whole
    list (EXP18, 2026-12-13, for memory): only the key fields written out (and packets) are kept, and the fragments are
    normalised and predicted in slices of `chunk` rows, a whole multiple of the batch, so every batch holds the same
    fragments in the same order as before. Returns the keys (SCORE_FIELDS) and the float32 scores."""
    assert chunk % BATCH == 0
    X, K, _, _ = load(frag, ids, SCORE_FIELDS + ("packets",))
    s = np.empty(len(X), np.float32)
    for i in range(0, len(X), chunk):
        s[i:i + chunk] = model.predict(normalise(X[i:i + chunk], K[i:i + chunk], tw), batch_size=BATCH, verbose=0)[:, 0]
    return K, s


def normalise(X, keys, tw):
    from util_functions import static_min_max
    mins, maxs = static_min_max(time_window=tw)
    rng = (maxs - mins).astype(np.float32)
    N = X   # in place, the same float32 operations as 1.0 - (maxs - X) / rng (X is not used after this call)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.subtract(maxs.astype(np.float32), N, out=N); np.divide(N, rng, out=N); np.subtract(1.0, N, out=N)
    np.nan_to_num(N, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    N[np.arange(X.shape[1])[None, :] >= keys["packets"][:, None]] = 0.0
    return N[..., None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frag", required=True); ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--score", nargs="*", default=[]); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(2)
    np.random.seed(42); tf.random.set_seed(42)
    ids = lambda p: [l.strip() for l in open(p) if l.strip()]
    Xtr, Ktr, tw, n = load(a.frag, ids(a.train), ("packets", "label")); Xva, Kva, _, _ = load(a.frag, ids(a.val), ("packets", "label"))
    if a.check:
        from util_functions import static_min_max, normalize_and_padding
        mins, maxs = static_min_max(time_window=tw); i = np.arange(min(2000, len(Xtr)))
        ref = np.array(normalize_and_padding([Xtr[j, :Ktr["packets"][j]].astype(np.float64) for j in i], mins, maxs, n))
        print("normalisation max |diff|", float(np.abs(ref - normalise(Xtr[i].copy(), Ktr[i], tw)[..., 0]).max()))
    Ntr, Nva = normalise(Xtr, Ktr, tw), normalise(Xva, Kva, tw)
    del Xtr, Xva
    from lucid_cnn import Conv2DModel, PATIENCE   # official model and patience
    from tensorflow.keras.callbacks import EarlyStopping
    c = json.loads(a.cfg)
    model = Conv2DModel("NSB2P-LUCID", Ntr.shape[1:], Ntr.shape[2], kernels=c["kernels"], kernel_rows=3,
                        learning_rate=c["learning_rate"], regularization=c["regularization"], dropout=c["dropout"])
    rng = np.random.default_rng(42); p = rng.permutation(len(Ntr))
    Ntr = Ntr[p]; ytr = Ktr["label"][p]; del p, Ktr   # the shuffled copy replaces the original (one copy less)
    t0 = time.time()
    h = model.fit(Ntr, ytr, batch_size=c["batch_size"], epochs=a.epochs, verbose=2,
                  validation_data=(Nva, Kva["label"]), callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=PATIENCE)])
    fit_s = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    json.dump({"epochs": len(h.history["loss"]), "fit_s": fit_s, "n_train": int(len(Ntr)), "n_val": int(len(Nva)),
               "val_loss": [float(v) for v in h.history["val_loss"]]}, open(os.path.join(a.out, "fit.json"), "w"))
    del Ntr
    for spec in a.score:
        name, path = spec.split("=", 1)
        K, s = score(model, a.frag, ids(path), tw)
        np.savez(os.path.join(a.out, f"{name}.npz"), scenario_id=K["scenario_id"], src=K["src"], dst=K["dst"],
                 first_ts=K["first_ts"], last_ts=K["last_ts"], score=s)
        del K, s
    print(f"fit {fit_s:.0f} s, {len(h.history['loss'])} epochs", flush=True)


if __name__ == "__main__":
    main()
