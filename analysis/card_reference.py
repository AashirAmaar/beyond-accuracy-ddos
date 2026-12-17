"""Batch reference implementations of two CARD signals, used by card_online.check() to confirm the online values.

  rolling_corr(x, y, H, flat)  causal rolling Pearson correlation over the last H bins (beta and gamma)
  cohort(flows, L)             per-flow cohort channels: robust z-score of log load against the active flows'
                               median and MAD, change relative to the median change, percentile rank
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def rolling_corr(x, y, H, flat):
    """Causal rolling correlation along axis 0 for one flow (1-D arrays)."""
    n = len(x)
    out = np.zeros(n)
    if n < 3:
        return out
    xp = np.r_[np.full(H - 1, np.nan), x]
    yp = np.r_[np.full(H - 1, np.nan), y]
    X = sliding_window_view(xp, H)
    Y = sliding_window_view(yp, H)
    m = ~(np.isnan(X) | np.isnan(Y))
    cnt = m.sum(1)
    Xz = np.where(m, X, 0.0); Yz = np.where(m, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = Xz.sum(1) / cnt; my = Yz.sum(1) / cnt
        dx = np.where(m, X - mx[:, None], 0.0); dy = np.where(m, Y - my[:, None], 0.0)
        sx = np.sqrt((dx ** 2).sum(1) / cnt); sy = np.sqrt((dy ** 2).sum(1) / cnt)
        r = (dx * dy).sum(1) / cnt / (sx * sy)
    ok = (cnt >= 3) & (sx >= flat) & (sy > 1e-9)
    out[ok] = r[ok]
    return out


def cohort(flows, L):
    """Per-flow cohort channels (dict key -> 3 x L array)."""
    keys = list(flows)
    if not keys:
        return {}
    M = np.log1p(np.stack([flows[k][0] for k in keys]))          # F x L
    act = M > 0
    Mn = np.where(act, M, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(Mn, axis=0)
        mad = np.nanmedian(np.abs(Mn - med), axis=0)
    med = np.nan_to_num(med); mad = np.nan_to_num(mad)
    z = np.where(act, (M - med) / (1.4826 * mad + 0.1), 0.0)
    dM = np.diff(M, axis=1, prepend=M[:, :1])                     # first bin: no change
    prev = np.concatenate([np.zeros((M.shape[0], 1), bool), act[:, :-1]], axis=1)
    act2 = act | prev                                             # active now or just before
    with np.errstate(all="ignore"):
        dmed = np.nan_to_num(np.nanmedian(np.where(act2, dM, np.nan), axis=0))
    rel = np.where(act2, dM - dmed, 0.0)
    n_act = act.sum(0)
    rank = pd.DataFrame(np.where(act, M, np.nan)).rank(axis=0, method="average").values  # ties averaged
    pct = np.where(act, (rank - 1) / np.maximum(n_act - 1, 1), 0.0)
    return {k: np.stack([z[i], rel[i], np.clip(pct[i], 0, 1)]) for i, k in enumerate(keys)}
