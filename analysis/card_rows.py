"""CARD's rows of one NSB-2P scenario (EXP16 plan §2.4; final-run code).

rows(feat, sid, mode, flats) runs analysis/card_online.py's CardOnline over the scenario's gateway 100-ms counters
(<sid>_gateway_bins100.parquet of capture_features) and returns one row per host-pair flow-bin toward the server in
bins >= 20 (windows k >= 2), with
  keys      scenario_id, src, proto, bin, win (= bin // 10)
  label     y (source is an attacker of the scenario, activity-aware by construction), cls (attack / benign_tcp /
            benign_udp from the source's role in the capture-point flow table)
  features  the flow columns of CardOnline (packets mode: share, rate, beta, gamma, C, 160 sequence channels) and the
            19 stage-1 window columns of the bin (prefixed "w_"); for every extra flat threshold f in flats[1:],
            beta_f<f> and gamma_f<f> (the only columns the flat threshold changes)
win_rows(...) returns the stage-1 rows: one per bin >= 20 with the 19 window columns and yb = at least one attacker
flow-bin toward the server in that bin.
Sealed paths go through sealed_guard.check.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import card_online  # noqa: E402
import nsb2p_common as N  # noqa: E402
import sealed_guard  # noqa: E402

POP = ["active_flows", "new_flows_2s", "departed_flows_2s"]   # D28 / D33: population-count window features
FIRST_BIN = 20


def roles(feat, sid):
    f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet")), columns=["src", "src_role"])
    return f.drop_duplicates("src").set_index("src").src_role


def _run(b, mode, flat):
    import nsb2p_pcap as P
    rec, lo, hi = card_online.records(b)
    empty = {c: v[:0] for c, v in next(iter(rec.values())).items()}
    co = card_online.CardOnline(mode, P.ip_int(N.SERVER), flat=flat)
    F, K, W = [], [], []
    for t in range(lo, hi + 1):
        keys, X, w = co.update(t, rec.get(t, empty))
        if t >= FIRST_BIN:
            W.append(np.r_[t, w])
            if len(keys):
                F.append(X); K.append(np.c_[np.full(len(keys), t), keys])
    K = np.vstack(K); X = np.vstack(F).astype(np.float32)
    return K, X, np.vstack(W), co


def rows(feat, sid, mode="packets", flats=(None,)):
    import nsb2p_pcap as P
    b = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_bins100.parquet")))
    K, X, W, co = _run(b, mode, flats[0])
    df = pd.DataFrame(X, columns=co.flow_cols)
    for f in flats[1:]:
        K2, X2, _, _ = _run(b, mode, f)
        assert np.array_equal(K, K2)
        j = [co.flow_cols.index("beta"), co.flow_cols.index("gamma")]
        df[f"beta_f{f:g}"] = X2[:, j[0]]; df[f"gamma_f{f:g}"] = X2[:, j[1]]
    wdf = pd.DataFrame(W[:, 1:].astype(np.float32), columns=["w_" + c for c in co.win_cols])
    wpos = pd.Series(np.arange(len(W)), index=W[:, 0].astype(int))
    df = pd.concat([df, wdf.iloc[wpos.loc[K[:, 0]].to_numpy()].reset_index(drop=True)], axis=1)
    keys = K[:, 1]
    role = roles(feat, sid)
    src = pd.Series([P.ip_str(x) for x in (keys >> 8)])
    r = src.map(role)
    assert r.notna().all(), f"{sid}: flow-bin source without a role"
    head = pd.DataFrame({"scenario_id": sid, "src": src, "proto": (keys & 0xFF).astype(np.int16), "bin": K[:, 0].astype(np.int32),
                         "win": (K[:, 0] // 10).astype(np.int16), "y": (r == "attacker").astype(np.int8).to_numpy(),
                         "cls": r.map(N.CLS).to_numpy()})
    return pd.concat([head, df], axis=1)


def win_rows(r):
    """Stage-1 rows from rows(): one per bin present in r (bins without any flow toward the server have no flow-bin to
    score, so they are not needed), label yb = any attacker flow-bin in the bin."""
    wc = [c for c in r.columns if c.startswith("w_")]
    g = r.groupby("bin", sort=True)
    out = g[wc].first()
    out["yb"] = g.y.max().astype(np.int8)
    out["scenario_id"] = r.scenario_id.iloc[0]
    return out.reset_index()


def feature_cols(r, mode="packets"):
    """Flow columns (165 in packets mode) and window columns (19) of a rows() frame."""
    flow = [c for c in r.columns if c in ("share", "rate", "beta", "gamma", "C", "rho") or c.startswith("seq_")]
    win = [c for c in r.columns if c.startswith("w_")]
    return flow, win
