#!/usr/bin/env python3
"""CRITERIA C4 (amendment 3) for CARD v2: per-1-s-window cost of CARD v2's full feature computation from the per-flow
100-ms counters plus inference of all elements of the window, one CPU thread (EXP19 plan §3.4).

    OMP_NUM_THREADS=1 python3 analysis/card_v2_online.py --feat <capture_features dir> --sid <scenario> \
        --elem <EXP16b extract> --audit <EXP16b audit> --tuned <EXP16b tune> [--check-elem <elem dir>] --out <dir>

Input = what a flow exporter delivers every 100 ms: the bins100 records of the scenario (directional 5-tuple x bin:
pkts, syn, fin, rst, ack_only, data_pkts, retx, dupack, rtt_sum, rtt_n, rtt_min, rtt_max, iat_n, iat_min, iat_max and
the inter-arrival sum and sum of squares). bins100 stores iat_mean and iat_std instead of the last two; they are
rebuilt per bin (sum = mean n, sum of squares = n (std^2 + mean^2)) before the timed loop. Per window k, timed:
  1. ten bin updates of card_online.CardOnline (RESP: beta, gamma, C; COH: cohort channels c7-c9 and the 19 window
     columns), keeping each host-pair flow's row of its last active bin;
  2. the window's flow-window features of every directional 5-tuple from its ten bins (sums, min / max, iat and RTT
     statistics, the ten 100-ms packet counts), the reverse direction's counts, the k-1 and k-2 lags of the same
     5-tuple (absent = 0, presence flags) and the handshake features over k-2..k of every source;
  3. the feature matrix of the elements (5-tuple flow-windows toward the server, k >= 2) in CARD v2's column order and
     HistGB predict_proba (CARD v2 = card_v2_calib_none, fit of split seed 42, "all").
The model is fit before the loop (not timed). --check-elem compares the online feature matrix and scores with the
extract's element table of the scenario (card_v2.elements). Writes timing.csv (window, elements, seconds), check.json,
summary.json (p50, p99, max, windows, threads, load average before / after).
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import card_online as CO  # noqa: E402
import card_v2 as V  # noqa: E402
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import nsb2p_pcap as P  # noqa: E402
import sealed_guard  # noqa: E402

KEY = ["a", "b", "proto"]
SUMC = ["pkts", "syn", "fin", "rst", "ack_only", "data_pkts", "retx", "dupack", "rtt_n", "rtt_sum", "iat_sum", "iat_sq", "iat_n"]
REV = ["pkts", "syn", "ack_only", "data_pkts", "dupack"]


def load(feat, sid):
    b = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_bins100.parquet")))
    n = b.iat_n.to_numpy(float)
    m, s = b.iat_mean.fillna(0).to_numpy(), b.iat_std.fillna(0).to_numpy()
    b["iat_sum"] = m * n; b["iat_sq"] = n * (s * s + m * m)
    server = b.dst[b.dst_role == "server"].iloc[0]
    return b, server


class V2Online:
    def __init__(self, server, nolen, cols):
        self.srv = P.ip_int(server); self.server = server
        self.co = CO.CardOnline("packets", self.srv)
        self.nolen, self.cols = nolen, cols
        self.prev = []                 # flow-window frames of k-1, k-2 (toward the server), indexed by KEY
        self.hs = []                   # per-window (src, a, b, syn, rev_syn, comp) of TCP flows toward the server
        self.fc = self.co.flow_cols; self.ix = {c: self.fc.index(c) for c in ("beta", "gamma", "C")}
        self.jc = [self.fc.index(f"seq_{c}_t19") for c in ("c7", "c8", "c9")]

    def window(self, k, rec_bins, frames, empty):
        last = {}
        for t in range(10 * k, 10 * k + 10):
            r = rec_bins.get(t)
            if r is None:
                if self.co.t is None: continue          # before the first record of the run
                r = empty
            keys, X, w = self.co.update(t, r)
            for i, kk in enumerate(keys.tolist()): last[kk] = (X[i], w)
        fr = [frames[t] for t in range(10 * k, 10 * k + 10) if t in frames]
        if not fr:                                   # no record in the window: empty history entries, no element
            self.prev = (self.prev + [pd.DataFrame(columns=self.nolen, dtype=np.float32)])[-2:]
            self.hs = (self.hs + [pd.DataFrame(columns=["src", "a", "b", "syn", "rev_syn", "comp"])])[-3:]
            return None
        wb = pd.concat(fr, ignore_index=True)
        g = wb.groupby(KEY, sort=True)
        w = g[SUMC].sum()
        w = w.join(g[["iat_min", "rtt_min"]].min()).join(g[["iat_max", "rtt_max"]].max())
        sb = np.zeros((len(w), 10)); gi = g.ngroup().to_numpy()
        np.add.at(sb, (gi, (wb.bin.to_numpy() % 10)), wb.pkts.to_numpy(float))
        for i in range(10): w[f"pkts_b{i}"] = sb[:, i]
        w = w.reset_index()
        w["iat_mean"] = w.iat_sum / w.iat_n.replace(0, np.nan)
        w["iat_std"] = np.sqrt(np.maximum(w.iat_sq / w.iat_n.replace(0, np.nan) - w.iat_mean ** 2, 0))
        w["rtt_mean"] = w.rtt_sum / w.rtt_n.replace(0, np.nan)
        rv = w[KEY + REV].rename(columns={"a": "b", "b": "a", **{c: f"rev_{c}" for c in REV}})
        w = w.merge(rv, on=KEY, how="left").fillna({f"rev_{c}": 0 for c in REV})
        to = w[(w.b.to_numpy(np.int64) >> 16) == self.srv].reset_index(drop=True)
        cur = to.set_index(KEY)[self.nolen].astype(np.float32)
        # handshake features over k-2..k (card_v2._hs)
        t6 = to[to.proto == 6]
        self.hs.append(pd.DataFrame({"src": t6.a.to_numpy() >> 16, "a": t6.a.to_numpy(), "b": t6.b.to_numpy(),
                                     "syn": t6.syn.to_numpy(), "rev_syn": t6.rev_syn.to_numpy(),
                                     "comp": (t6.ack_only + t6.data_pkts).to_numpy()}))
        self.hs = self.hs[-3:]
        out = None
        if k >= 2 and len(to):
            X = {c: cur[c].to_numpy() for c in self.nolen}
            idx = cur.index
            for lag, p in zip((1, 2), (self.prev[-1] if len(self.prev) >= 1 else None, self.prev[-2] if len(self.prev) >= 2 else None)):
                m = p.reindex(idx) if p is not None else pd.DataFrame(index=idx, columns=self.nolen, dtype=np.float32)
                for c in self.nolen: X[f"{c}_l{lag}"] = m[c].fillna(0).to_numpy(np.float32)
                X[f"present_l{lag}"] = m[self.nolen[0]].notna().to_numpy().astype(np.float32)
            h = pd.concat(self.hs, ignore_index=True)
            h = h.groupby(["src", "a", "b"], sort=False)[["syn", "rev_syn", "comp"]].sum()
            att = (h.syn > 0).astype(np.int64); done = ((h.syn > 0) & (h.comp > 0)).astype(np.int64)
            hh = pd.DataFrame({"syn": h.syn, "rev_syn": h.rev_syn, "att": att, "done": done}).groupby(level="src").sum()
            src = to.a.to_numpy() >> 16
            hs = hh.reindex(src)
            syn, rsy, at, dn = (hs[c].to_numpy(float) for c in ("syn", "rev_syn", "att", "done"))
            has = ~np.isnan(syn)
            X["hs_syn"] = np.where(has, syn, 0); X["hs_synack"] = np.where(has, rsy, 0)
            X["hs_synack_ratio"] = np.where(has & (syn > 0), rsy / np.maximum(syn, 1), -1.0)
            X["hs_attempts"] = np.where(has, at, 0); X["hs_completed"] = np.where(has, dn, 0)
            X["hs_completion"] = np.where(has & (at > 0), dn / np.maximum(at, 1), -1.0)
            X["hs_halfopen"] = np.where(has, at - dn, 0)
            X["hs_halfopen_share"] = np.where(has & (at > 0), (at - dn) / np.maximum(at, 1), -1.0)
            # RESP / COH: the host-pair flow's row of its last active bin in window k
            hk = (src << 8) | to.proto.to_numpy()
            rows = [last.get(int(x)) for x in hk]
            nan = np.full(len(V.RESP_COLS) + len(V.COH_COLS), np.nan)
            R = np.array([np.r_[[x[0][self.ix["beta"]], x[0][self.ix["gamma"]], x[0][self.ix["C"]]], x[0][self.jc], x[1]]
                          if x is not None else nan for x in rows], float)
            for j, c in enumerate(V.RESP_COLS + V.COH_COLS): X[c] = R[:, j]
            M = np.empty((len(to), len(self.cols)), np.float32)
            for j, c in enumerate(self.cols):
                v = np.asarray(X[c], np.float64)
                M[:, j] = np.where(np.isnan(v), 0, v) if c in V.RF_COLS else v
            out = (to[KEY].assign(win=k), M)
        self.prev = (self.prev + [cur])[-2:]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True); ap.add_argument("--sid", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--elem", required=True); ap.add_argument("--audit", required=True); ap.add_argument("--tuned", required=True)
    ap.add_argument("--check-elem", default=""); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from threadpoolctl import threadpool_limits
    load0 = os.getloadavg()
    M = V.V2(a.elem, a.audit, E.load_units())
    cfg = json.load(open(os.path.join(a.tuned, "card_v2", "selection.json")))["config"]
    cfg = dict(cfg, calib="none", groups="RF+HS+RESP+COH")
    cols = M.cols(cfg)
    b, server = load(a.feat, a.sid)
    rec, lo, hi = CO.records(b)
    empty = {c: v[:0] for c, v in next(iter(rec.values())).items()}
    b["a"] = b.a.astype(np.int64); b["b"] = b.b.astype(np.int64)
    frames = {int(t): g[KEY + ["bin"] + SUMC + ["iat_min", "iat_max", "rtt_min", "rtt_max"]].reset_index(drop=True)
              for t, g in b.groupby("bin", sort=True)}
    with threadpool_limits(1):
        bundle = M.fit(cfg, a.seed, "all")
        model = bundle["m"]
        O = V2Online(server, list(V.NOLEN), cols)
        T, K, rows = [], [], []
        for k in range(lo // 10, hi // 10 + 1):
            t0 = time.perf_counter()
            r = O.window(k, rec, frames, empty)
            if r is not None:
                keys, X = r
                s = model.predict_proba(X)[:, 1]
            dt = time.perf_counter() - t0
            if r is not None:
                T.append(dt); K.append((k, len(X))); rows.append((keys, X, s))
    load1 = os.getloadavg()
    tm = pd.DataFrame(K, columns=["window", "elements"]); tm["seconds"] = T
    tm.to_csv(os.path.join(a.out, "timing.csv"), index=False)
    t2 = tm[tm.window >= 2]
    summ = {"scenario": a.sid, "windows": int(len(t2)), "elements_max": int(t2.elements.max()), "p50_ms": float(t2.seconds.quantile(0.5) * 1e3),
            "p99_ms": float(t2.seconds.quantile(0.99) * 1e3), "max_ms": float(t2.seconds.max() * 1e3),
            "pass_p99_le_100ms": bool(t2.seconds.quantile(0.99) <= 0.1), "threads": 1, "loadavg_before": load0, "loadavg_after": load1,
            "host_pair_flows_toward_server": int(b[b.dst_role == "server"].groupby(["src", "proto"]).ngroups)}
    if a.check_elem:
        keys = pd.concat([r[0] for r in rows], ignore_index=True); X = np.concatenate([r[1] for r in rows]); s = np.concatenate([r[2] for r in rows])
        keys["src"] = [P.ip_str(x >> 16) for x in keys.a.to_numpy()]
        o = keys.assign(i=np.arange(len(keys))).sort_values(["a", "b", "proto", "win"], kind="stable")
        e = pd.read_parquet(sealed_guard.check(os.path.join(a.check_elem, "elem", f"{a.sid}.parquet")))
        ok_keys = len(e) == len(o) and (e.src.to_numpy() == o.src.to_numpy()).all() and (e.win.to_numpy() == o.win.to_numpy()).all()
        Xo, so = X[o.i.to_numpy()], s[o.i.to_numpy()]
        Xe = e[cols].to_numpy(np.float32)
        with threadpool_limits(1): se = model.predict_proba(Xe)[:, 1]
        d = np.abs(np.nan_to_num(Xo, nan=-7e7) - np.nan_to_num(Xe, nan=-7e7))
        rel = d / np.maximum(np.abs(np.nan_to_num(Xe)), 1)
        bad_cols = [cols[j] for j in np.flatnonzero((rel > 1e-5).any(0))]
        summ["check"] = {"keys_equal": bool(ok_keys), "elements": int(len(e)), "features_max_rel_diff": float(rel.max()),
                         "columns_over_1e-5": bad_cols, "scores_max_abs_diff": float(np.abs(so - se).max()),
                         "scores_share_within_1e-6": float((np.abs(so - se) <= 1e-6).mean())}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
