#!/usr/bin/env python3
"""CARD's inputs computed online from per-flow 100-ms counters (decisions D16, D19, D20; METHOD_PLAN §3 criterion 4).

Input = what a flow exporter keeps (NetFlow/IPFIX-style, 100-ms active timeout, with TCP performance fields as some
IPFIX exporters provide): per directional flow and 100-ms bin, packets, bytes, data segments, retransmissions and RTT
samples (sum, count): the `<id>_<view>_bins100.parquet` tables of analysis/capture_features.py. CardOnline consumes
one bin at a time, keeps only bounded state (the last 2H bins), and never looks ahead; per bin it returns

  flows   one row per host-pair flow toward the server (src, proto) active in the bin:
          share, rate, beta (responsiveness), gamma (cause coupling), C (congestion), [rho, bytes mode only],
          and the H-step sequence channels of the temporal detector (seq_<ch>_t<j>, j = H-1 is the current bin)
  window  one row of stage-1 window features (load, RTT, retransmissions, active / new / departed flows, cohort
          dispersion, share of flows that sped up, top share, Gini, load from risers while RTT rises, 2-s means)

Formulas follow CARD's earlier offline (batch) feature code: per-flow signals (share, rho, rate, beta, gamma, C),
sequence channels c0-c6, cohort channels c7-c9 and the stage-1 window features. H = 20 bins.

Modes (D19):
  packets  (CARD in 1B)   every load quantity is a packet count: share, rate (packets/s), sequence load channels,
                          cohort channels, window load features. Channels c0 (log bytes) and c2 (mean packet size)
                          do not exist; rho does not exist (capacity in packets/s depends on packet size).
  bytes    (ablation)     as the batch code: load in bytes, rate in Mbps, rho = rate / capacity, channels c0-c6.

Deliberate differences from the batch code, so that the computation is online and label-free:
  1. C uses ALL TCP traffic toward the server (the batch per-flow code selected benign TCP by label; its sequence
     and stage-1 code already used all TCP).
  2. RTT is carried forward only; before the first RTT sample it is 0 (the batch code interpolated / back-filled, i.e. used
     later bins). RTT inflation = RTT - lowest RTT seen so far.
  3. No whole-capture flow filter (the batch code dropped flows with < 20 packets over the whole capture, a future-dependent rule);
     a causal minimum-packets rule belongs to the detector.
  4. Stage 1: Gini, share of flows that sped up and departed flows used every flow of the whole run (including flows
     not started yet). Here: Gini over flows active in the bin; share sped up over flows active in the bin or the
     previous bin (the population the batch change dispersion already used); a flow "departs" when it has been idle for
     D = 10 bins (1 s, an exporter's inactive timeout), counted at that bin.
Everything else, including the batch code's handling of a flow's first bin and zero-filled gaps, is reproduced; batch_reference()
recomputes the per-flow signals with the batch rolling_corr and cohort functions (card_reference.py) and the window features with pandas
rolling windows, and check() asserts agreement with the online values.

    python3 analysis/card_online.py --bins <dir> --ids <ids.txt> --out <dir> [--mode packets|bytes] [--check]
           [--time]    # per-1-s-window cost of the feature computation (criterion 4), one thread
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

H, BIN_S, DEPART_IDLE = 20, 0.1, 10
CAP_MBPS = 50.0
FLAT = {"bytes": 0.01, "packets": 1.0}     # rate-change std below which beta = gamma = 0 (Mbps / packets per s)


class CardOnline:
    """Online CARD inputs. update(t, rec) takes the counter records of bin t as numpy arrays (integer addresses, as an
    exporter delivers them) and returns (keys, X, window): keys = int64 flow keys (src << 8 | proto) of the host-pair
    flows toward the server active in bin t, X = their feature matrix (columns self.flow_cols), window = stage-1
    feature vector (columns self.win_cols). Only numpy on the hot path."""

    def __init__(self, mode="packets", server=None, h=H, flat=None, cap_mbps=CAP_MBPS):
        assert mode in ("packets", "bytes")
        self.mode, self.server, self.h = mode, int(server), h
        self.flat = FLAT[mode] if flat is None else flat
        self.cap = cap_mbps
        self.scale = 8 / BIN_S / 1e6 if mode == "bytes" else 1 / BIN_S          # load per bin -> rate
        self.ch = (["c0", "c1", "c2", "c3", "c4", "c5", "c6"] if mode == "bytes" else ["c1", "c3", "c4", "c5", "c6"]) + ["c7", "c8", "c9"]
        self.flow_cols = ["share", "rate", "beta", "gamma", "C"] + (["rho"] if mode == "bytes" else []) + \
                         [f"seq_{c}_t{j}" for c in self.ch for j in range(h)]
        self.win_cols = ["load_mean", "load_max", "load_change", "rtt_mean", "rtt_change", "retx_frac", "active_flows",
                         "new_flows_2s", "departed_flows_2s"] + \
                        [n + sfx for n in ("change_dispersion", "share_sped_up", "top_share", "gini",
                                           "load_from_risers_when_rtt_up") for sfx in ("", "_2s")]
        self.slot, self.first_seen = {}, {}
        self._alloc(64)
        self.gmax = 2 * h + 1
        self.G = {k: np.zeros(self.gmax) for k in ("la", "rtt", "lrtt", "retx", "data", "C", "new", "gone", "disp",
                                                    "sped", "top", "gini", "risers", "agg", "retxf_seq")}
        self.rtt_cur, self.rtt_min, self.t, self.lo, self.k = 0.0, np.inf, None, None, 0
        self.la0 = self.lr0 = None

    def _alloc(self, cap, old=None):
        h = self.h
        z = lambda *sh: np.zeros(sh)
        new = dict(load=z(cap, h), pk=z(cap, h), by=z(cap, h), dr=np.full((cap, h), np.nan), coh=z(cap, 3, h),
                   r_prev=z(cap), first=np.zeros(cap, np.int64), last=np.zeros(cap, np.int64),
                   key=np.zeros(cap, np.int64), live=np.zeros(cap, bool))
        if old is not None:
            for k, v in old.items(): new[k][: len(v)] = v
        for k, v in new.items(): setattr(self, k, v)

    def _register(self, keys, t):
        """Slots for new keys (vectorized writes; one dict operation per new flow)."""
        free = np.flatnonzero(~self.live)
        if len(free) < len(keys):
            n = len(self.live)
            self._alloc(max(2 * n, n + len(keys)), {k: getattr(self, k) for k in
                        ("load", "pk", "by", "dr", "coh", "r_prev", "first", "last", "key", "live")})
            free = np.flatnonzero(~self.live)
        sl = free[: len(keys)]
        for k, s in zip(keys.tolist(), sl.tolist()): self.slot[k] = s
        self.live[sl] = True; self.key[sl] = keys
        self.load[sl] = 0; self.pk[sl] = 0; self.by[sl] = 0; self.coh[sl] = 0; self.r_prev[sl] = 0
        fs = np.array([self.first_seen.setdefault(k, t) for k in keys.tolist()], np.int64)
        self.first[sl] = fs
        # a returning flow (expired after > H + 1 idle bins) restarts with a zero history, as the batch code's zero-filled gap;
        # its pairs are valid after its original first bin
        tau = np.arange(t - self.h, t)[None, :]            # history bins before t
        self.dr[sl] = np.where(tau > fs[:, None], 0.0, np.nan)
        return sl

    def _push(self, name, v):
        g = self.G[name]; g[:-1] = g[1:]; g[-1] = v

    def _hist(self, name, m):
        """Last m values of a global series, zero-padded before the run start."""
        g = self.G[name][-m:]
        n = min(self.k, m)
        return np.r_[np.zeros(m - n), g[m - n:]] if n < m else g

    def update(self, t, rec):
        if self.t is not None:
            assert t == self.t + 1, "bins must be consecutive (pass empty records for empty bins)"
        self.t = t; h = self.h
        if self.lo is None: self.lo = t
        self.k += 1
        tv = rec["dst"] == self.server
        tcp = tv & (rec["proto"] == 6)
        # congestion context (all TCP toward the server; no labels)
        rn = rec["rtt_n"][tcp].sum()
        if rn > 0:
            self.rtt_cur = rec["rtt_sum"][tcp].sum() / rn * 1e3
            self.rtt_min = min(self.rtt_min, self.rtt_cur)
        infl = self.rtt_cur - self.rtt_min if np.isfinite(self.rtt_min) else 0.0
        data = float(rec["data_pkts"][tcp].sum()); retx = float(rec["retx"][tcp].sum())
        C = infl + 100 * (retx / data if data > 0 else 0.0)
        # host-pair load in this bin
        kk = (rec["src"][tv] << 8) | rec["proto"][tv]
        fk, inv = np.unique(kk, return_inverse=True)
        fp = np.bincount(inv, weights=rec["pkts"][tv], minlength=len(fk)).astype(float)
        fb = np.bincount(inv, weights=rec["bytes"][tv], minlength=len(fk)).astype(float)
        fx = fb if self.mode == "bytes" else fp
        agg = float(fx.sum())
        idx = np.fromiter((self.slot.get(k, -1) for k in fk.tolist()), np.int64, len(fk))
        newm = idx < 0
        n_new = int(sum(k not in self.first_seen for k in fk[newm].tolist()))
        if newm.any(): idx[newm] = self._register(fk[newm], t)
        self.last[idx] = t
        live = np.flatnonzero(self.live)
        # shift histories, write this bin (0 for live flows without traffic)
        for nm in ("load", "pk", "by", "dr"):
            a = getattr(self, nm); a[live, :-1] = a[live, 1:]; a[live, -1] = 0.0
        self.coh[live, :, :-1] = self.coh[live, :, 1:]; self.coh[live, :, -1] = 0.0
        x_prev = self.load[live, -2].copy()
        self.load[idx, -1] = fx; self.pk[idx, -1] = fp; self.by[idx, -1] = fb
        r_now = self.load[live, -1] * self.scale
        self.dr[live, -1] = np.where(self.first[live] < t, r_now - self.r_prev[live], np.nan)
        self.r_prev[live] = r_now
        # cohort channels (card_reference.cohort) on log1p load
        lv = self.load[live, -1]
        M, Mp = np.log1p(lv), np.log1p(x_prev)
        act, actp = lv > 0, x_prev > 0
        dM = M - Mp if t > self.lo else np.zeros(len(live))
        z = np.zeros(len(live)); rel = np.zeros(len(live)); pct = np.zeros(len(live))
        if act.any():
            Ma = M[act]; med = np.median(Ma); mad = np.median(np.abs(Ma - med))
            z[act] = (Ma - med) / (1.4826 * mad + 0.1)
            pct[act] = (rankdata(Ma) - 1) / max(act.sum() - 1, 1)
        act2 = act | actp
        if act2.any():
            rel[act2] = dM[act2] - np.median(dM[act2])
        self.coh[live, 0, -1] = z; self.coh[live, 1, -1] = rel; self.coh[live, 2, -1] = np.clip(pct, 0, 1)
        # global series and stage-1 per-bin statistics (causal variants, see the module docstring)
        prev_rtt = self.G["rtt"][-1] if self.k > 1 else self.rtt_cur
        d2 = dM[act2]
        a_ = np.sort(lv[act]); n_ = a_.size
        dR = self.rtt_cur - prev_rtt
        for nm, v in (("la", np.log1p(agg)), ("rtt", self.rtt_cur), ("lrtt", np.log1p(self.rtt_cur)),
                      ("retx", retx), ("data", data), ("C", C), ("new", n_new), ("agg", agg),
                      ("retxf_seq", retx / max(data, 1.0)),
                      ("disp", d2.std() if d2.size else 0.0), ("sped", (d2 > 0.3).mean() if d2.size else 0.0),
                      ("top", (lv / max(agg, 1.0)).max() if lv.size else 0.0),
                      ("gini", 1 - 2 * (np.cumsum(a_) / max(a_.sum(), 1.0)).sum() / n_ + 1 / n_ if n_ else 0.0),
                      ("risers", (lv * ((dM > 0.3) & (dR > 0))).sum() / max(agg, 1.0)),
                      ("gone", float((t - self.last[live] == DEPART_IDLE).sum()))):
            self._push(nm, v)
        X = self._flow_matrix(t, idx, fx, agg, C)
        W = self._window_vector()
        # expire flows idle for more than H + 1 bins
        dead = live[t - self.last[live] > h + 1]
        if dead.size:
            self.live[dead] = False
            for k in self.key[dead].tolist(): del self.slot[k]
        return fk, X, W

    def _corr(self, X, Y):
        m = ~(np.isnan(X) | np.isnan(Y)); cnt = m.sum(1)
        Xz, Yz = np.where(m, X, 0.0), np.where(m, Y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = Xz.sum(1) / cnt, Yz.sum(1) / cnt
            dx, dy = np.where(m, X - mx[:, None], 0.0), np.where(m, Y - my[:, None], 0.0)
            sx, sy = np.sqrt((dx ** 2).sum(1) / cnt), np.sqrt((dy ** 2).sum(1) / cnt)
            r = (dx * dy).sum(1) / cnt / (sx * sy)
        ok = (cnt >= 3) & (sx >= self.flat) & (sy > 1e-9)
        return np.where(ok, r, 0.0)

    def _flow_matrix(self, t, idx, fx, agg, C):
        h, n = self.h, len(idx)
        if not n: return np.zeros((0, len(self.flow_cols)))
        Cs = self._hist("C", h + 1); Cs = np.where(np.arange(h + 1) >= h + 1 - min(self.k, h + 1), Cs, np.nan)
        yb, yg = Cs[:-1], np.diff(Cs)                       # C(tau - 1), dC(tau) for tau = t-H+1 .. t
        tau = np.arange(t - h + 1, t + 1)
        valid = tau[None, :] > self.first[idx][:, None]     # batch code: no pair at or before the flow's first bin
        X = np.where(valid, self.dr[idx], np.nan)
        rate = fx * self.scale
        cols = [fx / agg, rate, -self._corr(X, np.where(valid, yb, np.nan)), self._corr(X, np.where(valid, yg, np.nan)),
                np.full(n, C)] + ([rate / self.cap] if self.mode == "bytes" else [])
        aggs = self._hist("agg", h)
        ch = {"c1": np.log1p(self.pk[idx]), "c3": np.broadcast_to(np.log1p(aggs), (n, h)),
              "c4": np.broadcast_to(self._hist("lrtt", h), (n, h)), "c5": np.broadcast_to(self._hist("retxf_seq", h), (n, h)),
              "c6": self.load[idx] / np.maximum(aggs, 1.0)[None, :],
              "c7": self.coh[idx, 0], "c8": self.coh[idx, 1], "c9": self.coh[idx, 2]}
        if self.mode == "bytes":
            ch["c0"] = np.log1p(self.by[idx])
            ch["c2"] = np.where(self.pk[idx] > 0, self.by[idx] / np.maximum(self.pk[idx], 1) / 1500, 0.0)
        return np.hstack([np.column_stack(cols)] + [ch[c] for c in self.ch])

    def _window_vector(self):
        h, G, k = self.h, self.G, self.k
        la, lr = G["la"], G["lrtt"]
        if self.la0 is None: self.la0, self.lr0 = la[-1], lr[-1]
        w = lambda name: G[name][-min(k, h):]
        # batch code: x - rolling_mean(x).shift(H).bfill(); before H + 1 bins the reference is the run's first value
        ref = la[-1 - h - min(h, k - h) + 1: len(la) - h].mean() if k > h else self.la0
        lref = lr[-1 - h] if k > h else self.lr0
        v = [w("la").mean(), w("la").max(), la[-1] - ref, w("lrtt").mean(), lr[-1] - lref,
             w("retx").sum() / max(w("data").sum(), 1.0), np.log1p((self.load[self.live, -1] > 0).sum()),
             w("new").sum(), w("gone").sum()]
        for nm in ("disp", "sped", "top", "gini", "risers"):
            v += [G[nm][-1], w(nm).mean()]
        return np.array(v)


def records(bins100):
    """Offline helper: bins100 table -> {bin: dict of arrays} with integer addresses (what an exporter delivers)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines"))
    import nsb2p_pcap as P
    b = bins100[["bin", "src", "dst", "proto", "pkts", "bytes", "data_pkts", "retx", "rtt_sum", "rtt_n"]]
    ips = pd.unique(pd.concat([b.src, b.dst]))
    code = {s: P.ip_int(s) for s in ips}
    arr = {c: b[c].to_numpy() for c in b.columns if c not in ("src", "dst")}
    arr["src"] = b.src.map(code).to_numpy(np.int64); arr["dst"] = b.dst.map(code).to_numpy(np.int64)
    arr["proto"] = arr["proto"].astype(np.int64)
    order = np.argsort(arr["bin"], kind="stable"); bins = arr["bin"][order]
    cuts = np.flatnonzero(np.diff(bins)) + 1
    out = {}
    for seg in np.split(order, cuts):
        out[int(arr["bin"][seg[0]])] = {c: v[seg] for c, v in arr.items()}
    return out, int(bins.min()), int(bins.max())


def run(bins100, server, mode="packets"):
    """Feed a scenario bin by bin; returns (flows DataFrame, windows DataFrame, seconds per bin update)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines"))
    import nsb2p_pcap as P
    rec, lo, hi = records(bins100)
    empty = {c: v[:0] for c, v in next(iter(rec.values())).items()}
    co = CardOnline(mode, P.ip_int(server))
    F, W, T = [], [], []
    for t in range(lo, hi + 1):
        r = rec.get(t, empty)
        t0 = time.perf_counter()
        keys, X, w = co.update(t, r)
        T.append(time.perf_counter() - t0)
        if len(keys):
            f = pd.DataFrame(X, columns=co.flow_cols)
            f.insert(0, "proto", keys & 0xFF); f.insert(0, "src", [P.ip_str(x) for x in (keys >> 8)]); f.insert(0, "bin", t)
            F.append(f)
        W.append(dict(bin=t, **dict(zip(co.win_cols, w))))
    return pd.concat(F, ignore_index=True), pd.DataFrame(W), np.array(T)


# ---------------------------------------------------------------- batch reference (card_reference.py, causal C)
def batch_reference(bins100, server, mode="packets"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from card_reference import rolling_corr, cohort
    b = bins100[bins100.dst == server]
    lo, hi = int(bins100.bin.min()), int(bins100.bin.max()); L = hi - lo + 1; bins = np.arange(lo, hi + 1)
    t = b[b.proto == 6]
    s = lambda col, d=t: np.bincount(d.bin.values - lo, weights=d[col].values.astype(float), minlength=L)
    rs, rn, data, retx = s("rtt_sum"), s("rtt_n"), s("data_pkts"), s("retx")
    rtt = pd.Series(np.where(rn > 0, rs / np.maximum(rn, 1) * 1e3, np.nan)).ffill().fillna(0).values
    seen = np.cumsum(rn > 0) > 0
    rmin = pd.Series(np.where(rn > 0, rtt, np.nan)).cummin().ffill().values
    infl = np.where(seen, rtt - rmin, 0.0)
    C = infl + 100 * np.where(data > 0, retx / np.maximum(data, 1), 0.0)
    col = "bytes" if mode == "bytes" else "pkts"
    scale = 8 / BIN_S / 1e6 if mode == "bytes" else 1 / BIN_S
    agg = s(col, b)
    out = []
    for (src, proto), f in b.groupby(["src", "proto"], sort=False):
        x = np.bincount(f.bin.values - lo, weights=f[col].values.astype(float), minlength=L)
        i0, i1 = np.flatnonzero(x)[[0, -1]]
        xs = x[i0:i1 + 1]; r = xs * scale; c = C[i0:i1 + 1]
        dr = np.r_[np.nan, np.diff(r)]
        beta = -rolling_corr(dr, np.r_[np.nan, c[:-1]], H, FLAT[mode])
        gamma = rolling_corr(dr, np.r_[np.nan, np.diff(c)], H, FLAT[mode])
        k = xs > 0
        out.append(pd.DataFrame({"bin": bins[i0:i1 + 1][k], "src": src, "proto": proto, "share": (xs / agg[i0:i1 + 1])[k],
                                 "rate": r[k], "beta": beta[k], "gamma": gamma[k], "C": c[k]}))
    flows = pd.concat(out, ignore_index=True)
    # cohort channels at the current bin (batch function on the run's flow matrix)
    keys = list(b.groupby(["src", "proto"], sort=False).groups)
    Mx = {k: (np.bincount(g.bin.values - lo, weights=g[col].values.astype(float), minlength=L), None)
          for k, g in b.groupby(["src", "proto"], sort=False)}
    coh = cohort(Mx, L)
    cc = [(k[0], k[1], bins[j], *coh[k][:, j]) for k in keys for j in np.flatnonzero(Mx[k][0])]
    flows = flows.merge(pd.DataFrame(cc, columns=["src", "proto", "bin", "c7", "c8", "c9"]), on=["src", "proto", "bin"])
    # window features (pandas rolling; batch formulas with the causal variants of the docstring)
    la, lr = np.log1p(agg), np.log1p(rtt)
    roll = lambda x: pd.Series(x).rolling(H, min_periods=1)
    W = pd.DataFrame({"bin": bins, "load_mean": roll(la).mean().values, "load_max": roll(la).max().values,
                      "load_change": la - roll(la).mean().shift(H).bfill().values, "rtt_mean": roll(lr).mean().values,
                      "rtt_change": lr - pd.Series(lr).shift(H).bfill().values,
                      "retx_frac": roll(retx).sum().values / np.maximum(roll(data).sum().values, 1)})
    # cohort / population window statistics, causal variants (module docstring, item 4), on the flow matrix
    Mx_ = np.stack([Mx[k][0] for k in keys]); act = Mx_ > 0
    lM = np.log1p(Mx_); dM = np.diff(lM, axis=1, prepend=lM[:, :1])
    actp = np.concatenate([np.zeros((len(keys), 1), bool), act[:, :-1]], axis=1); act2 = act | actp
    firstb = act.argmax(1)
    new = np.bincount(firstb, minlength=L).astype(float)
    gone = np.zeros(L)
    for j in range(DEPART_IDLE, L):
        gone[j] = (act[:, j - DEPART_IDLE] & ~act[:, j - DEPART_IDLE + 1: j + 1].any(1)).sum()
    dR = np.diff(rtt, prepend=rtt[0])
    disp, sped, top, gini, ris = (np.zeros(L) for _ in range(5))
    for j in range(L):
        d2 = dM[act2[:, j], j]
        disp[j] = d2.std() if d2.size else 0.0; sped[j] = (d2 > 0.3).mean() if d2.size else 0.0
        top[j] = (Mx_[:, j] / max(agg[j], 1.0)).max()
        a_ = np.sort(Mx_[act[:, j], j]); n_ = a_.size
        gini[j] = 1 - 2 * (np.cumsum(a_) / max(a_.sum(), 1.0)).sum() / n_ + 1 / n_ if n_ else 0.0
        ris[j] = (Mx_[:, j] * ((dM[:, j] > 0.3) & (dR[j] > 0))).sum() / max(agg[j], 1.0)
    W["active_flows"] = np.log1p(act.sum(0)); W["new_flows_2s"] = roll(new).sum().values
    W["departed_flows_2s"] = roll(gone).sum().values
    for nm, v in (("change_dispersion", disp), ("share_sped_up", sped), ("top_share", top), ("gini", gini),
                  ("load_from_risers_when_rtt_up", ris)):
        W[nm] = v; W[nm + "_2s"] = roll(v).mean().values
    return flows, W


def check(bins100, server, mode):
    f_on, w_on, _ = run(bins100, server, mode)
    f_b, w_b = batch_reference(bins100, server, mode)
    k = ["src", "proto", "bin"]
    m = f_on.merge(f_b, on=k, suffixes=("", "_ref"))
    res = {"rows_online": len(f_on), "rows_ref": len(f_b), "rows_matched": len(m)}
    for c in ["share", "rate", "beta", "gamma", "C"]:
        res[c] = float(np.nanmax(np.abs(m[c] - m[c + "_ref"]))) if len(m) else np.nan
    for c, rc in (("seq_c7_t19", "c7"), ("seq_c8_t19", "c8"), ("seq_c9_t19", "c9")):
        res[c] = float(np.nanmax(np.abs(m[c] - m[rc])))
    mw = w_on.merge(w_b, on="bin", suffixes=("", "_ref"))
    for c in [c for c in w_b.columns if c != "bin"]:
        res["win_" + c] = float(np.nanmax(np.abs(mw[c] - mw[c + "_ref"])))
    res["window_features_checked"] = len(w_b.columns) - 1
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", required=True, help="folder of <id>_<view>_bins100.parquet (capture_features.py)")
    ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="gateway"); ap.add_argument("--mode", default="packets", choices=["packets", "bytes"])
    ap.add_argument("--server", default="10.2.1.2"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sealed_guard
    os.makedirs(a.out, exist_ok=True)
    for sid in [l.strip() for l in open(a.ids) if l.strip()]:
        p = sealed_guard.check(os.path.join(a.bins, f"{sid}_{a.view}_bins100.parquet"))
        b = pd.read_parquet(p)
        if a.check:
            print(sid, a.mode, json.dumps(check(b, a.server, a.mode))); continue
        f, w, T = run(b, a.server, a.mode)
        f.to_parquet(os.path.join(a.out, f"{sid}_{a.view}_card_{a.mode}_flows.parquet"), index=False)
        w.to_parquet(os.path.join(a.out, f"{sid}_{a.view}_card_{a.mode}_windows.parquet"), index=False)
        print(sid, a.mode, len(f), "flow-bins", flush=True)


if __name__ == "__main__":
    main()
