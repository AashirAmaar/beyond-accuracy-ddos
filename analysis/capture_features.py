#!/usr/bin/env python3
"""Capture-point features of NSB-2P for CARD (METHOD_PLAN §1.2, §4c; decisions D2, D16, D17).

    python3 analysis/capture_features.py --sim <run>/sim --ids <ids.txt> --out <dir> [--view gateway|server] [--jobs N]

One pass over a scenario's capture (analysis/baselines/nsb2p_pcap.py: streaming reader, sealed guard on every open)
writes two sparse tables per scenario, only for (flow, bin) pairs in which the flow sent at least one packet at the
monitoring point:

  <id>_bins100.parquet   directional 5-tuple x 100 ms bin: the channels of CARD's flow bins
                         (the same channels as CARD's earlier offline flow bins): pkts, bytes, payload, syn, fin, rst, retx, dupack,
                         rtt_sum, rtt_n; plus ack_only and data_pkts.
  <id>_flow1s.parquet    directional 5-tuple x 1-s window (window k = [k, k+1) s of simulation time, as the
                         NSB-2 window files): the same counts, inter-arrival statistics, RTT statistics, the reverse
                         direction's counts, and the ten 100-ms packet counts of the window (pkts_b0 ... pkts_b9).
  <id>_win1s.parquet     per 1-s window: population summaries (active flows toward / from the server, new flows,
                         packets, SYNs, RTT samples). Population features have their own shortcut (§1.4) and are
                         audited before use.
  columns.csv            every column with its group (written once per output folder).

Column groups (columns.csv). CARD's inputs use only `count`, `timing`, `tcp`, `rtt` (and, after the audit,
`population`); **never `length`** (D16). `meta` and `label` are not inputs.
  count       packet counts, counted per IP datagram (a fragmented datagram counts once; D16)
  timing      inter-arrival statistics of the flow's packets
  tcp         SYN, FIN, RST, pure ACKs, data segments, retransmissions, duplicate ACKs (TCP semantics: a segment is
              "data" when its TCP payload is non-zero; the length itself is not a feature)
  rtt         RTT samples: data segment -> first ACK whose ack number equals the segment's end, in the reverse
              flow, within H = 3 s; Karn-safe: a segment whose end is seen again in the same flow within H gives no
              sample; attributed to the data-sending flow and bin. Samples are emitted once the segment's horizon
              has closed, so the result does not depend on how the capture is chunked
  length      bytes, payload bytes, mean packet size: depend on packet length; excluded from CARD (D16)
  population  window-level counts across flows
Fragments (D16): no fragment field is extracted, and fragmentation reaches no CARD-eligible column. A non-first IP
fragment (no transport header; only benign video datagrams exceed the MTU) is attributed to its datagram, i.e. to the
flow and 100-ms bin of the last first-fragment (MF set) of the same source and destination; it adds only to the
`length` columns (bytes, payload) of that bin. Packet counts, inter-arrival times, the 100-ms counts and the
population counts are per datagram. Non-first fragments without a first fragment before them are dropped (counted
in `orphan_fragments` of the window table's attributes; none expected).

Labels (D17, activity-aware): label = 1 when the row's source is an attacker address of the scenario (src_role
"attacker" in its own window file); a row exists only if that directional flow sent at least one datagram in the
bin or window, so an attacker that sent nothing in a window has no row there. `label_attacker_flow` (either endpoint
an attacker) is kept for checks; rows toward an attacker are not expected (the simulated server never replies to
attack traffic). `in_attack_window` (the scenario's attack interval
overlaps the window) is kept as meta for analyses; it is not the label.
The server address (the monitored service) is the server role of the window file.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "baselines")); sys.path.insert(0, HERE)
import nsb2p_pcap as P  # noqa: E402

KEY = ["a", "b", "proto"]
H = 3.0                              # RTT horizon (s): ACK lag limit and Karn window            # directional flow: a = src<<16|sport, b = dst<<16|dport
CNT = ["pkts", "syn", "fin", "rst", "ack_only", "data_pkts", "retx", "dupack", "rtt_n"]
SUMS = CNT + ["bytes", "payload", "rtt_sum", "iat_sum", "iat_sq", "iat_n"]
GROUPS = {"pkts": "count", "syn": "tcp", "fin": "tcp", "rst": "tcp", "ack_only": "tcp", "data_pkts": "tcp",
          "retx": "tcp", "dupack": "tcp", "rtt_n": "rtt", "rtt_sum": "rtt", "rtt_mean": "rtt", "rtt_min": "rtt",
          "rtt_max": "rtt", "bytes": "length", "payload": "length", "mean_pkt_size": "length",
          "iat_mean": "timing", "iat_std": "timing", "iat_min": "timing", "iat_max": "timing", "iat_n": "timing",
          "rev_pkts": "count", "rev_syn": "tcp", "rev_ack_only": "tcp", "rev_data_pkts": "tcp", "rev_dupack": "tcp",
          "rev_bytes": "length", **{f"pkts_b{i}": "count" for i in range(10)},
          "n_flows_in": "population", "n_flows_out": "population", "n_new_flows_in": "population",
          "pkts_in": "population", "pkts_out": "population", "syn_in": "population", "rtt_n_all": "population",
          "rtt_mean_all": "population",
          "label": "label", "label_attacker_flow": "label"}
SYN, FIN, RST, ACK = 0x02, 0x01, 0x04, 0x10


class State:
    """What must survive a chunk boundary."""
    def __init__(self):
        self.last_ts = {}        # flow -> ts of its last packet (IAT)
        self.max_end = {}        # flow -> highest TCP end sequence seen (retransmissions)
        self.last_ack = {}       # flow -> last ack number (duplicate ACKs)
        self.frag = {}           # (src, dst) -> (sport, dport, proto) of the last first fragment
        self.pending = None      # data segments whose RTT horizon is still open
        self.seen = set()        # flows seen so far (new-flow counts)
        self.orphans = 0         # non-first fragments without a preceding first fragment (dropped)


def _carry(keys, values, store, default):
    """Per row, the value stored for its key before this chunk (default if none)."""
    return np.array([store.get(k, default) for k in keys], dtype=float)


def chunk_features(r, st):
    n = len(r)
    first = r["frag_off"] == 0
    l4 = P.l4_present(r)
    sport = np.where(l4, r["sport"], 0).astype(np.int64); dport = np.where(l4, r["dport"], 0).astype(np.int64)
    proto = np.where(first, r["proto"], 0).astype(np.int64)
    # fold non-first fragments into the flow of their datagram's first fragment (same src, dst; MF set)
    mf_first = first & ((r["ip_flags"] & 0x20) > 0)
    bins = np.floor(r["ts"] * 10).astype(np.int64)     # 100-ms bin; non-first fragments take their datagram's bin
    orphan = np.zeros(n, bool)
    if (~first).any() or mf_first.any():
        d = pd.DataFrame({"s": r["src"], "d": r["dst"], "sp": np.where(mf_first, sport, np.nan),
                          "dp": np.where(mf_first, dport, np.nan), "pr": np.where(mf_first, proto, np.nan),
                          "bn": np.where(mf_first, np.floor(r["ts"] * 10), np.nan), "anchor": mf_first})
        g = d.groupby(["s", "d"], sort=False)
        ff = g[["sp", "dp", "pr", "bn"]].ffill()
        nf = ~first
        sp, dp, pr, bn = ff.sp.values, ff.dp.values, ff.pr.values, ff.bn.values
        miss = nf & np.isnan(sp)
        if miss.any():                               # anchor in an earlier chunk
            prev = [st.frag.get((int(s), int(t)), (np.nan,) * 4) for s, t in zip(r["src"][miss], r["dst"][miss])]
            sp[miss], dp[miss], pr[miss], bn[miss] = np.array(prev, dtype=float).T
        ok = nf & ~np.isnan(sp)
        sport[ok], dport[ok], proto[ok] = sp[ok].astype(np.int64), dp[ok].astype(np.int64), pr[ok].astype(np.int64)
        bins[ok] = bn[ok].astype(np.int64)
        orphan = nf & np.isnan(sp)
        st.orphans += int(orphan.sum())
        last = d[mf_first].groupby(["s", "d"]).tail(1)
        for s, t, a_, b_, c_, e_ in zip(last.s, last.d, last.sp, last.dp, last.pr, last.bn):
            st.frag[(int(s), int(t))] = (a_, b_, c_, e_)
    a = (r["src"].astype(np.int64) << 16) | sport
    b = (r["dst"].astype(np.int64) << 16) | dport
    ts = r["ts"]
    tcp = l4 & (r["proto"] == 6)
    fl = r["tcp_flags"].astype(np.int64)
    plen = np.where(tcp, r["tcp_len"], 0).astype(np.int64)
    data = tcp & (plen > 0)
    syn, fin, rst = tcp & (fl & SYN > 0), tcp & (fl & FIN > 0), tcp & (fl & RST > 0)
    ack_only = tcp & (fl & ACK > 0) & ~data & ~syn & ~fin & ~rst
    f = pd.DataFrame({"a": a, "b": b, "proto": proto, "ts": ts, "i": np.arange(n)})
    keys = list(zip(a.tolist(), b.tolist(), proto.tolist()))
    # inter-arrival per directional flow between datagrams (first fragments and unfragmented packets), across chunks
    dg = first
    prev_ts = np.full(n, np.nan)
    prev_ts[dg] = f[dg].groupby(KEY, sort=False).ts.shift(1).values
    miss = dg & np.isnan(prev_ts)
    if miss.any():
        prev_ts[miss] = [st.last_ts.get(k, np.nan) for k, m in zip(keys, miss) if m]
    iat = ts - prev_ts                                  # NaN for non-first fragments
    # retransmissions: a data segment whose end does not pass the highest end seen before in the flow
    end = r["tcp_seq"].astype(np.int64) + plen
    endd = pd.Series(np.where(data, end, -1))
    prev_max = endd.groupby([f.a, f.b, f.proto], sort=False).cummax().groupby([f.a, f.b, f.proto], sort=False).shift(1)
    pm = prev_max.values.astype(float)
    carried = np.array([st.max_end.get(k, -1) for k in keys], float)
    pm = np.fmax(np.nan_to_num(pm, nan=-1), carried)
    retx = data & (end <= pm)
    # duplicate ACKs: pure ACK with the same ack number as the flow's previous ACK-bearing packet
    acks = pd.Series(np.where(tcp & (fl & ACK > 0), r["tcp_ack"].astype(np.int64), np.nan))
    prev_ack = acks.groupby([f.a, f.b, f.proto], sort=False).ffill().groupby([f.a, f.b, f.proto], sort=False).shift(1).values
    pa = np.isnan(prev_ack)
    if pa.any():
        prev_ack[pa] = [st.last_ack.get(k, np.nan) for k, m in zip(keys, pa) if m]
    dupack = ack_only & (r["tcp_ack"].astype(np.int64) == prev_ack)
    # RTT (see the module docstring): segments stay pending until t_d + H < the chunk's last time
    new = pd.DataFrame({"a": a[data], "b": b[data], "proto": proto[data], "end": end[data], "t_d": ts[data],
                        "bin": bins[data], "t_a": np.nan, "karn": False})
    D = new if st.pending is None else pd.concat([st.pending, new], ignore_index=True)
    ackm = tcp & ((fl & ACK) > 0)
    A = pd.DataFrame({"a": b[ackm], "b": a[ackm], "proto": proto[ackm],      # reversed key = the data flow
                      "end": r["tcp_ack"][ackm].astype(np.int64), "t_a2": ts[ackm]})
    D = D.reset_index(drop=True)
    m = D[D.t_a.isna()].reset_index().merge(A, on=["a", "b", "proto", "end"], how="inner")
    m = m[(m.t_a2 > m.t_d) & (m.t_a2 - m.t_d <= H)].groupby("index").t_a2.min()
    D.loc[m.index, "t_a"] = m.values
    samples, st.pending = _emit(D, ts[-1])
    # update carried state from this chunk's last values
    last = f[dg].groupby(KEY, sort=False).tail(1)
    for k, t in zip(zip(last.a, last.b, last.proto), last.ts): st.last_ts[k] = t
    me = endd.groupby([f.a, f.b, f.proto], sort=False).max()
    for k, v in me.items():
        if v >= 0: st.max_end[k] = max(v, st.max_end.get(k, -1))
    la = acks.groupby([f.a, f.b, f.proto], sort=False).last()
    for k, v in la.items():
        if not np.isnan(v): st.last_ack[k] = v
    pk = pd.DataFrame({"a": a, "b": b, "proto": proto, "bin": bins, "pkts": dg.astype(np.int64), "syn": syn, "fin": fin, "rst": rst,
                       "ack_only": ack_only, "data_pkts": data, "retx": retx, "dupack": dupack,
                       "bytes": r["ip_len"].astype(np.int64), "payload": np.where(l4, np.where(tcp, plen, np.maximum(r["udp_len"].astype(np.int64) - 8, 0)), r["ip_len"].astype(np.int64) - 20),
                       "iat_sum": np.nan_to_num(iat), "iat_sq": np.nan_to_num(iat) ** 2, "iat_n": ~np.isnan(iat),
                       "iat_min": np.where(np.isnan(iat), np.inf, iat), "iat_max": np.where(np.isnan(iat), -np.inf, iat)})
    agg = {c: "sum" for c in ["pkts", "syn", "fin", "rst", "ack_only", "data_pkts", "retx", "dupack", "bytes",
                               "payload", "iat_sum", "iat_sq", "iat_n"]}
    agg |= {"iat_min": "min", "iat_max": "max"}
    part = pk[~orphan].groupby(KEY + ["bin"], sort=False).agg(agg)
    rs = samples.groupby(KEY + ["bin"]).rtt.agg(rtt_sum="sum", rtt_n="size", rtt_min="min", rtt_max="max")
    return part, rs


def _emit(D, now, final=False):
    """Split D into finished samples (horizon closed) and still-pending segments. Karn: a segment end seen twice in
    the same flow within H gives no sample (both copies)."""
    D = D.sort_values(["a", "b", "proto", "end", "t_d"], kind="stable")
    g = D.groupby(["a", "b", "proto", "end"], sort=False).t_d
    bad = ((D.t_d - g.shift(1)) <= H) | ((g.shift(-1) - D.t_d) <= H) | D.karn.astype(bool)
    D = D.assign(karn=bad)                       # kept on rows that stay pending (partner may be emitted first)
    closed = np.full(len(D), True) if final else (D.t_d + H < now).values
    done = D[closed]
    s = done[~done.karn & done.t_a.notna()]
    return s.assign(rtt=s.t_a - s.t_d)[["a", "b", "proto", "bin", "rtt"]], D[~closed]


def extract(sim_dir, sid, view="gateway"):
    cap, win = P.scenario_files(sim_dir, sid, view)
    role, a0, a1, kind = P.roles(win)
    return extract_packets(P.read(cap), sid, role, a0, a1, kind, view)


def extract_packets(packets, sid, role, a0, a1, kind, view="gateway"):
    """extract() on any iterable of packet arrays (nsb2p_pcap DTYPE, capture order) with a role map
    (address int -> role, one "server"). EXP18 (CIC-DDoS2019) passes its own reader; extract() is unchanged."""
    server = [ip for ip, r in role.items() if r == "server"][0]
    st, parts, rtts = State(), [], []
    for r in packets:
        p, rs = chunk_features(r, st)
        parts.append(p); rtts.append(rs)
    if st.pending is not None and len(st.pending):
        fs, _ = _emit(st.pending, np.inf, final=True)
        rtts.append(fs.groupby(KEY + ["bin"]).rtt.agg(rtt_sum="sum", rtt_n="size", rtt_min="min", rtt_max="max"))
    num = pd.concat(parts).groupby(level=[0, 1, 2, 3]).agg(
        {**{c: "sum" for c in ["pkts", "syn", "fin", "rst", "ack_only", "data_pkts", "retx", "dupack", "bytes",
                                "payload", "iat_sum", "iat_sq", "iat_n"]}, "iat_min": "min", "iat_max": "max"})
    rt = pd.concat(rtts).groupby(level=[0, 1, 2, 3]).agg({"rtt_sum": "sum", "rtt_n": "sum", "rtt_min": "min", "rtt_max": "max"})
    bins100 = num.join(rt, how="left").fillna({"rtt_sum": 0.0, "rtt_n": 0}).reset_index()
    bins100 = bins100.astype({"a": np.int64, "b": np.int64, "proto": np.int64, "bin": np.int64})
    bins100["win"] = bins100["bin"] // 10
    # 1-s flow windows
    agg = {c: "sum" for c in ["pkts", "syn", "fin", "rst", "ack_only", "data_pkts", "retx", "dupack", "bytes",
                               "payload", "iat_sum", "iat_sq", "iat_n", "rtt_sum", "rtt_n"]}
    agg |= {"iat_min": "min", "iat_max": "max", "rtt_min": "min", "rtt_max": "max"}
    w = bins100.groupby(KEY + ["win"]).agg(agg)
    sub = bins100.assign(sb=bins100["bin"] % 10).pivot_table(index=KEY + ["win"], columns="sb", values="pkts",
                                                              aggfunc="sum", fill_value=0)
    sub = sub.reindex(columns=range(10), fill_value=0); sub.columns = [f"pkts_b{i}" for i in range(10)]
    w = w.join(sub).reset_index()
    rev = w[KEY + ["win", "pkts", "syn", "ack_only", "data_pkts", "dupack", "bytes"]].rename(
        columns={"a": "b", "b": "a", **{c: f"rev_{c}" for c in ["pkts", "syn", "ack_only", "data_pkts", "dupack", "bytes"]}})
    w = w.merge(rev, on=KEY + ["win"], how="left").fillna({f"rev_{c}": 0 for c in ["pkts", "syn", "ack_only", "data_pkts", "dupack", "bytes"]})
    for t in (bins100, w):
        t["iat_mean"] = t.iat_sum / t.iat_n.replace(0, np.nan)
        t["iat_std"] = np.sqrt(np.maximum(t.iat_sq / t.iat_n.replace(0, np.nan) - t.iat_mean ** 2, 0))
        t["rtt_mean"] = t.rtt_sum / t.rtt_n.replace(0, np.nan)
        t["mean_pkt_size"] = t.bytes / t.pkts
        for c in ("iat_min", "iat_max"): t[c] = t[c].replace([np.inf, -np.inf], np.nan)
        _meta(t, sid, role, server, a0, a1, kind)
    w["in_attack_window"] = (w.win + 1 > a0) & (w.win < a1)
    # population per 1-s window
    to_srv, from_srv = w.dst == P.ip_str(server), w.src == P.ip_str(server)
    first_win = w.groupby(KEY).win.transform("min")
    pop = pd.DataFrame({
        "n_flows_in": w[to_srv].groupby("win").size(), "n_flows_out": w[from_srv].groupby("win").size(),
        "n_new_flows_in": w[to_srv & (w.win == first_win)].groupby("win").size(),
        "pkts_in": w[to_srv].groupby("win").pkts.sum(), "pkts_out": w[from_srv].groupby("win").pkts.sum(),
        "syn_in": w[to_srv].groupby("win").syn.sum(), "rtt_n_all": w.groupby("win").rtt_n.sum(),
        "rtt_mean_all": w.groupby("win").rtt_sum.sum() / w.groupby("win").rtt_n.sum().replace(0, np.nan),
    }).fillna({"n_flows_in": 0, "n_flows_out": 0, "n_new_flows_in": 0, "pkts_in": 0, "pkts_out": 0, "syn_in": 0})
    pop = pop.reset_index().assign(scenario_id=sid, view=view)
    assert (bins100.pkts > 0).all(), "a bin row without a datagram"
    w.attrs["orphan_fragments"] = st.orphans; pop["orphan_fragments"] = st.orphans
    drop = ["iat_sum", "iat_sq"]
    return bins100.drop(columns=drop), w.drop(columns=drop), pop


def _meta(t, sid, role, server, a0, a1, kind):
    src, dst = t.a.values.astype(np.int64) >> 16, t.b.values.astype(np.int64) >> 16
    t["src"] = [P.ip_str(x) for x in src]; t["dst"] = [P.ip_str(x) for x in dst]
    t["sport"] = t.a.values.astype(np.int64) & 0xFFFF; t["dport"] = t.b.values.astype(np.int64) & 0xFFFF
    t["src_role"] = [role.get(int(x), "unknown") for x in src]; t["dst_role"] = [role.get(int(x), "unknown") for x in dst]
    t["label_attacker_flow"] = ((t.src_role == "attacker") | (t.dst_role == "attacker")).astype(int)
    t["label"] = ((t.src_role == "attacker") & (t.pkts > 0)).astype(int)   # activity-aware (D17): attacker-sent
    t["scenario_id"] = sid; t["attack_kind"] = kind; t["attack_start"] = a0; t["attack_stop"] = a1


def write_columns(out):
    rows = [(c, g) for c, g in GROUPS.items()]
    rows += [(c, "meta") for c in ["a", "b", "proto", "bin", "win", "src", "dst", "sport", "dport", "src_role",
                                   "dst_role", "scenario_id", "attack_kind", "attack_start", "attack_stop",
                                   "in_attack_window", "view"]]
    pd.DataFrame(rows, columns=["column", "group"]).to_csv(os.path.join(out, "columns.csv"), index=False)


def one(sim, sid, view, out):
    dst = os.path.join(out, f"{sid}_{view}_flow1s.parquet")
    if os.path.exists(dst): return f"{sid} exists"
    b, w, p = extract(sim, sid, view)
    b.to_parquet(os.path.join(out, f"{sid}_{view}_bins100.parquet"), index=False)
    p.to_parquet(os.path.join(out, f"{sid}_{view}_win1s.parquet"), index=False)
    w.to_parquet(dst + ".tmp", index=False); os.replace(dst + ".tmp", dst)       # written last: marks completion
    return f"{sid} {len(w)} flow-windows, {int(w.label.sum())} attack"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="gateway", choices=["gateway", "server"])
    ap.add_argument("--jobs", type=int, default=1, help="scenarios in parallel (processes)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); write_columns(a.out)
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.jobs == 1:
        for sid in ids: print(one(a.sim, sid, a.view, a.out), flush=True)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, a.sim, sid, a.view, a.out) for sid in ids]
        for i, f in enumerate(as_completed(futs), 1): print(f"[{i}/{len(ids)}]", f.result(), flush=True)


if __name__ == "__main__":
    main()
