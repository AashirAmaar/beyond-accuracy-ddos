"""ROCKET (Dempster, Petitjean and Webb, 2020) over each flow's recent 100-ms history, numpy and scikit-learn only.

Random dilated convolution kernels over random channel subsets; per kernel the share of positive outputs (PPV) and
the maximum; then a ridge classifier with built-in cross-validated regularisation. Input: columns seq_c{c}_t{j}
(C channels x H steps; t{H-1} is the current bin). Used by card_train.py for design C4. fit(df, y) and score(df);
higher = more attack-like.
"""
import re
import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler


def seq_array(df, prefix="seq_"):
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        raise ValueError("no sequence columns: the input has no seq_c{c}_t{j} columns")
    idx = [tuple(map(int, re.findall(r"\d+", c[len(prefix):]))) for c in cols]
    C = max(i[0] for i in idx) + 1
    H = max(i[1] for i in idx) + 1
    order = [f"{prefix}c{c}_t{t}" for c in range(C) for t in range(H)]
    X = df[order].to_numpy(dtype=np.float32).reshape(len(df), C, H)
    return np.nan_to_num(X)


class _Base:
    def __init__(self, schema, seed=0):
        self.s, self.seed = schema, seed

    def _static(self, df):
        if not self.s.features:
            return None
        return df[self.s.features].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0).values

    def _norm_fit(self, X):
        self.mu = X.mean(axis=(0, 2), keepdims=True)
        self.sd = X.std(axis=(0, 2), keepdims=True) + 1e-6

    def _norm(self, X):
        return (X - self.mu) / self.sd


class Rocket(_Base):
    name = "rocket"

    def __init__(self, schema, seed=0, n_kernels=None):
        super().__init__(schema, seed)
        import os
        self.n = n_kernels or int(os.environ.get("ROCKET_KERNELS", 500))

    def _make_kernels(self, C, H):
        rng = np.random.default_rng(self.seed)
        ks = []
        for _ in range(self.n):
            L = int(rng.choice([3, 5, 7]))
            max_exp = np.log2(max(1.0, (H - 1) / (L - 1)))
            d = int(2 ** rng.uniform(0, max_exp))
            nc = int(rng.integers(1, C + 1))
            ch = rng.choice(C, nc, replace=False)
            w = rng.normal(0, 1, (nc, L)); w -= w.mean()
            pad = bool(rng.integers(0, 2))
            ks.append((ch, w, d, float(rng.uniform(-1, 1)), pad, L))
        return ks

    def _transform(self, X):
        N, C, H = X.shape
        F = np.empty((N, 2 * len(self.k)), dtype=np.float32)
        for i, (ch, w, d, b, pad, L) in enumerate(self.k):
            span = (L - 1) * d
            Xc = X[:, ch, :]
            if pad:
                p = span // 2
                Xc = np.pad(Xc, ((0, 0), (0, 0), (p, span - p)))
            out_len = Xc.shape[2] - span
            if out_len <= 0:
                F[:, 2 * i] = 0; F[:, 2 * i + 1] = 0
                continue
            acc = np.full((N, out_len), b, dtype=np.float32)
            wf = w.astype(np.float32)
            for j in range(L):
                acc += (Xc[:, :, j * d: j * d + out_len] * wf[:, j][None, :, None]).sum(1)
            F[:, 2 * i] = (acc > 0).mean(1)
            F[:, 2 * i + 1] = acc.max(1)
        return F

    def _features(self, df, fit=False):
        X = seq_array(df)
        if fit:
            self._norm_fit(X)
            self.k = self._make_kernels(X.shape[1], X.shape[2])
        F = self._transform(self._norm(X))
        S = self._static(df)
        return F if S is None else np.hstack([F, S])

    def fit(self, df, y):
        import os
        cap = int(os.environ.get("ROCKET_MAX_TRAIN", 0))   # 0 = use every training row
        y = np.asarray(y)
        if cap and len(df) > cap:                           # memory cap: random subset of
            ix = np.random.default_rng(self.seed).choice(len(df), cap, replace=False)
            df, y = df.iloc[ix], y[ix]                      # the TRAINING rows only
        F = self._features(df, fit=True)
        self.sc = StandardScaler().fit(F)
        self.m = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(self.sc.transform(F), y)
        return self

    def score(self, df):
        return self.m.decision_function(self.sc.transform(self._features(df)))
