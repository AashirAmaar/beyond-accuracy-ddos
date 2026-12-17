#!/usr/bin/env python3
"""EXP17 adapter: NSB-2P captures -> Sec-CDAN input (official Sec-CDAN, external/sec-cdan, commit 9881168).

    python3 analysis/baselines/seccdan_adapter.py --sim <run>/sim --ids <ids.txt> --out <file.parquet>
            [--view gateway|server] [--packets 20] [--idle-timeout 0] [--masked]

Sec-CDAN reads one parquet per dataset (src/data/reader.py; format as external/sec-cdan/reproducibility/
dataset_sample.parquet): one row per biflow, index "src,sport,dst,dport,proto_<first timestamp>", list columns for the
first N packets (N = 20, config.yaml num_pkts):
  PL   IP total length (the sample's SYN rows are 60 = 20 + 40 bytes of TCP header with options)
  IAT  microseconds since the biflow's previous packet (first packet 0), integer
  DIR  0 = direction of the biflow's first packet, 1 = reverse
  WIN  TCP window size value as on the wire (0 for UDP)
  FLG  TCP flags (0 for UDP)
  TTL  IP TTL
  FEAT_PAD = N - packets present; LABEL (text) and LABEL-bin (0 benign, 1 attack).
Extra columns kept for the experiment's own splits and analysis (Sec-CDAN ignores them): SCENARIO, T_FIRST (s),
N_PKTS (all packets of the biflow, not only the first N).

Biflow = bidirectional 5-tuple over the whole 15-s capture (--idle-timeout 0); with --idle-timeout T > 0, a gap
longer than T seconds starts a new biflow. Packets without a transport header (non-first IP fragments of benign video
datagrams) form biflows keyed (src, 0, dst, 0, 0), as LUCID's parser keys them. Labels come from the scenario's window
file: a biflow is attack when either endpoint is an attacker address (activity-aware by construction; attacker hosts
send only during their attack). LABEL is "benign", "udp_flood" or "syn_flood".
Captures are read with nsb2p_pcap (sealed guard on every open).
Masked input (--masked; decision D16, METHOD_PLAN §4c): PL set to 0 and non-first IP fragments dropped (a datagram is
represented by its first fragment), so neither packet length nor fragmentation reaches Sec-CDAN; the experiment may
also leave PL out (--fields IAT DIR WIN FLG TTL). Column INPUT = "raw" or "masked".
"""
import argparse, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nsb2p_pcap as P  # noqa: E402


def extract_scenario(sim_dir, sid, view="gateway", n=20, idle=0.0, masked=False):
    if idle == 0:
        return extract_scenario_fast(sim_dir, sid, view, n, masked)
    return extract_scenario_loop(sim_dir, sid, view, n, idle, masked)


def extract_scenario_fast(sim_dir, sid, view="gateway", n=20, masked=False):
    """Vectorised equivalent of extract_scenario_loop for idle = 0 (one biflow per bidirectional 5-tuple over the
    capture): per chunk, packets are ranked within their biflow (counts carried across chunks) and the first n kept;
    DIR is relative to the endpoint of the biflow's first packet. Checked equal to the loop (--check-fast)."""
    cap, win = P.scenario_files(sim_dir, sid, view)
    role, a0, a1, kind = P.roles(win)
    attackers = np.array(sorted(a for a, r in role.items() if r == "attacker"), np.uint32)
    counts, first_ep, kept = {}, {}, []
    for r in P.read(cap):
        if masked:
            r = r[r["frag_off"] == 0]
            if not len(r): continue
        l4 = P.l4_present(r)
        sport = np.where(l4, r["sport"], 0).astype(np.uint64); dport = np.where(l4, r["dport"], 0).astype(np.uint64)
        proto = np.where(l4, r["proto"], 0).astype(np.uint64)
        a = (r["src"].astype(np.uint64) << 16) | sport; b = (r["dst"].astype(np.uint64) << 16) | dport
        d = pd.DataFrame({"lo": np.minimum(a, b), "hi": np.maximum(a, b), "proto": proto})
        rank = d.groupby(["lo", "hi", "proto"], sort=False).cumcount().to_numpy()
        k = pd.MultiIndex.from_frame(d)
        if counts:
            rank = rank + pd.Series(counts).reindex(k).fillna(0).to_numpy().astype(np.int64)
        c = d.groupby(["lo", "hi", "proto"], sort=False).size()
        for key, v in c.items(): counts[key] = counts.get(key, 0) + int(v)
        sel = rank < n
        if sel.any():
            kk = list(k[sel])
            for key, ep, rk in zip(kk, a[sel].tolist(), rank[sel].tolist()):
                if rk == 0: first_ep[key] = ep
            kept.append(pd.DataFrame({"key": kk, "ts": r["ts"][sel], "ep": a[sel], "PL": r["ip_len"][sel].astype(np.int64),
                                      "WIN": r["tcp_win"][sel].astype(np.int64), "FLG": r["tcp_flags"][sel].astype(np.int64),
                                      "TTL": r["ttl"][sel].astype(np.int64), "src": r["src"][sel], "sport": sport[sel],
                                      "dst": r["dst"][sel], "dport": dport[sel], "proto": proto[sel]}))
    d = pd.concat(kept, ignore_index=True)
    d["fwd"] = (d.ep.to_numpy() == d.key.map(first_ep).to_numpy()).astype(np.int64)
    out = []
    for key, g in d.groupby("key", sort=False):
        f = g.iloc[0]
        iat = np.r_[0, np.round(np.diff(g.ts.values) * 1e6)].astype(np.int64)
        att = bool(np.isin([f.src, f.dst], attackers).any())
        out.append({"index": f"{P.ip_str(f.src)},{f.sport},{P.ip_str(f.dst)},{f.dport},{f.proto}_{f.ts:.6f}",
                    "PL": (np.zeros(len(g)) if masked else g.PL.values).astype(np.int64), "IAT": iat, "DIR": (1 - g.fwd.values).astype(np.int64),
                    "WIN": g.WIN.values, "FLG": g.FLG.values, "TTL": g.TTL.values,
                    "LABEL": (f"{kind}_flood" if att else "benign"), "LABEL-bin": int(att), "FEAT_PAD": int(n - len(g)),
                    "SCENARIO": sid, "T_FIRST": float(f.ts), "N_PKTS": int(counts[key]),
                    "INPUT": "masked" if masked else "raw"})
    df = pd.DataFrame(out).set_index("index")
    df.index.name = None
    return df


def extract_scenario_loop(sim_dir, sid, view="gateway", n=20, idle=0.0, masked=False):
    cap, win = P.scenario_files(sim_dir, sid, view)
    role, a0, a1, kind = P.roles(win)
    attackers = np.array(sorted(a for a, r in role.items() if r == "attacker"), np.uint32)
    # per biflow: first-n packets, packet count, last time (for the idle timeout), carried across chunks
    state = {}              # key -> [flow_no, first_src_ep, packets_in_current_biflow, last_ts]
    total = {}              # (key, flow_no) -> packets
    rows = []
    for r in P.read(cap):
        if masked:
            r = r[r["frag_off"] == 0]
            if not len(r): continue
        l4 = P.l4_present(r)
        sport = np.where(l4, r["sport"], 0).astype(np.uint64); dport = np.where(l4, r["dport"], 0).astype(np.uint64)
        proto = np.where(l4, r["proto"], 0).astype(np.uint64)
        a = (r["src"].astype(np.uint64) << 16) | sport; b = (r["dst"].astype(np.uint64) << 16) | dport
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keys = list(zip(lo.tolist(), hi.tolist(), proto.tolist()))
        ts, src_ep = r["ts"], a
        # sequential pass (state carries across chunks and the idle timeout splits flows); keep only first-n packets
        for i, k in enumerate(keys):
            s = state.get(k)
            if s is None or (idle > 0 and ts[i] - s[3] > idle):
                s = state[k] = [0 if s is None else s[0] + 1, int(src_ep[i]), 0, ts[i]]
            if s[2] < n:
                rows.append((k, s[0], ts[i], int(src_ep[i] == s[1]), int(r["ip_len"][i]),
                             int(r["tcp_win"][i]), int(r["tcp_flags"][i]), int(r["ttl"][i]),
                             int(r["src"][i]), int(sport[i]), int(r["dst"][i]), int(dport[i]), int(proto[i])))
            s[2] += 1; s[3] = ts[i]
            total[(k, s[0])] = s[2]
    d = pd.DataFrame(rows, columns=["key", "fno", "ts", "fwd", "PL", "WIN", "FLG", "TTL",
                                    "src", "sport", "dst", "dport", "proto"])
    out = []
    for (key, fno), g in d.groupby(["key", "fno"], sort=False):
        f = g.iloc[0]
        iat = np.r_[0, np.round(np.diff(g.ts.values) * 1e6)].astype(np.int64)
        att = bool(np.isin([f.src, f.dst], attackers).any())
        out.append({"index": f"{P.ip_str(f.src)},{f.sport},{P.ip_str(f.dst)},{f.dport},{f.proto}_{f.ts:.6f}",
                    "PL": (np.zeros(len(g)) if masked else g.PL.values).astype(np.int64), "IAT": iat, "DIR": (1 - g.fwd.values).astype(np.int64),
                    "WIN": g.WIN.values.astype(np.int64), "FLG": g.FLG.values.astype(np.int64),
                    "TTL": g.TTL.values.astype(np.int64),
                    "LABEL": (f"{kind}_flood" if att else "benign"), "LABEL-bin": int(att), "FEAT_PAD": int(n - len(g)),
                    "SCENARIO": sid, "T_FIRST": float(f.ts), "N_PKTS": int(total[(key, fno)]),
                    "INPUT": "masked" if masked else "raw"})
    df = pd.DataFrame(out).set_index("index")
    df.index.name = None
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="gateway", choices=["gateway", "server"])
    ap.add_argument("--packets", type=int, default=20); ap.add_argument("--idle-timeout", type=float, default=0.0)
    ap.add_argument("--masked", action="store_true")
    ap.add_argument("--per-scenario", action="store_true", help="--out is a folder: one <id>.parquet per scenario")
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--check-fast", action="store_true")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.check_fast:
        for sid in ids:
            x = extract_scenario_fast(a.sim, sid, a.view, a.packets, a.masked)
            y = extract_scenario_loop(a.sim, sid, a.view, a.packets, 0.0, a.masked)
            x, y = x.sort_index(), y.sort_index()
            same = x.index.equals(y.index) and all(
                (x[c].map(list) == y[c].map(list)).all() if x[c].dtype == object else (x[c] == y[c]).all() for c in y.columns)
            print(sid, len(x), "biflows; fast == loop:", same, flush=True)
        return
    if a.per_scenario:
        os.makedirs(a.out, exist_ok=True)
        def one(sid):
            dst = os.path.join(a.out, f"{sid}.parquet")
            if os.path.exists(dst): return
            df = extract_scenario(a.sim, sid, a.view, a.packets, a.idle_timeout, a.masked)
            df.to_parquet(dst + ".tmp"); os.replace(dst + ".tmp", dst)
            print(sid, len(df), "biflows,", int(df["LABEL-bin"].sum()), "attack", flush=True)
        if a.jobs > 1:
            from joblib import Parallel, delayed
            Parallel(a.jobs)(delayed(one)(s) for s in ids)
        else:
            for s in ids: one(s)
        return
    parts = []
    for sid in ids:
        df = extract_scenario(a.sim, sid, a.view, a.packets, a.idle_timeout, a.masked)
        parts.append(df); print(sid, len(df), "biflows,", int(df["LABEL-bin"].sum()), "attack", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.concat(parts).to_parquet(a.out)


if __name__ == "__main__":
    main()
