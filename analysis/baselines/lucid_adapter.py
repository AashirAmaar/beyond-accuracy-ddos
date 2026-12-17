#!/usr/bin/env python3
"""EXP17 adapter: NSB-2P captures -> LUCID input (official LUCID, external/lucid, commit 960ef78).

LUCID's own parser (lucid_dataset_parser.py) reads pcaps with pyshark, which is too slow and too memory-hungry for
NSB-2P (up to 26 M packets per capture), and labels flows from hard-coded attacker/victim address lists of public
datasets. This adapter reproduces its per-packet features and its flow fragmentation from our captures and labels
from each scenario's own window file. Two steps:

  extract (analysis .venv):  captures -> one <scenario>.npz per scenario: unnormalized fragments
      python3 analysis/baselines/lucid_adapter.py extract --sim <run>/sim --ids <ids.txt> --out <dir>
              [--view gateway|server] [--time-window 10] [--packets 10] [--masked]
  h5 (LUCID environment, external/lucid/.venv):  fragments of a scenario list -> LUCID's normalized, padded h5
      external/lucid/.venv/bin/python analysis/baselines/lucid_adapter.py h5 --frag <dir> --ids <ids.txt> \
              --part train|val|test --dataset-id NSB2P --out <dir>
      writes <tw>t-<n>n-<dataset-id>-dataset-<part>.hdf5 (set_x, set_y), the names lucid_cnn.py --train/--predict
      glob for, plus <...>-<part>-keys.csv (scenario, 5-tuple, window start, label, packets) in set_x order.

What matches LUCID's parser (parse_packet, process_pcap, store_packet, apply_labels):
  - 11 features per packet in its order: timestamp, IP length, highest-layer hash (sha256 of the layer name mod 1e8),
    IP flags (tshark ip.flags: byte 6 of the IP header), protocols bitmask (its CountVectorizer over frame.protocols
    and powers of two), TCP length, TCP ack (relative; ns-3 starts every connection at sequence 0, so relative =
    raw, checked against tshark), TCP flags, TCP window size value, UDP length, ICMP type; zeros where LUCID pads.
  - Packets without a transport header (non-first IP fragments of benign video datagrams): LUCID's padding branch,
    flow id (src, 0, dst, 0, 0).
  - Time windows: a window starts at the first packet and the next starts at the first packet after start + tw
    (process_pcap); a fragment = up to n packets of one bidirectional 5-tuple in one window, keyed by the direction
    of its first packet; timestamps relative to the fragment's first packet (apply_labels); normalization by
    static_min_max(tw) and normalize_and_padding from LUCID's util_functions (h5 step, imported unchanged).
What differs, on purpose:
  - Labels: a fragment is attack (1) when either endpoint is an attacker address of the scenario (src_role
    "attacker" in its window file). Attacker hosts send nothing outside their attack, so every attack fragment has
    attacker packets (activity-aware by construction).
  - Highest layer / protocols: Wireshark 3.6 decodes TCP payload on port 5000 (the simulator's server port) as GSM
    over IP (ip.access) and leaves retransmitted payload undissected; here every captured payload is "data"
    (nsb2p_pcap.protocols_string). The mapping per traffic class stays one-to-one.
  - Masked input (--masked; decision D16, METHOD_PLAN §4c): IP length, TCP length and UDP length set to 0, IP flags
    (MF and the top fragment-offset bits) set to 0, non-first IP fragments dropped (a datagram is represented by its
    first fragment). Neither packet length nor fragmentation reaches LUCID; TCP flags, window and the presence of a
    payload ("data" layer) stay. The h5 step refuses to mix raw and masked fragments.
  - Keys also carry first_ts / last_ts (capture time of the fragment's first and last packet): the experiment maps a
    fragment to the 1-s units in which it has a packet (CRITERIA A.4).
  - No balancing and no random train/val/test split inside the adapter: splits are configuration-level and chosen
    by the experiment (EXP17), which passes the scenario lists.
"""
import argparse, csv, hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import sealed_guard  # noqa: E402

LUCID_PROTOCOLS = ['arp', 'data', 'dns', 'ftp', 'http', 'icmp', 'ip', 'ssdp', 'ssl', 'telnet', 'tcp', 'udp']  # util_functions.protocols
N_FEAT = 11


def _proto_bitmask(strings):
    """LUCID: CountVectorizer fitted on its protocol list, presence (not counts), dot powers of two."""
    from sklearn.feature_extraction.text import CountVectorizer
    v = CountVectorizer(); v.fit_transform(LUCID_PROTOCOLS)
    pw = np.array([2 ** i for i in range(len(LUCID_PROTOCOLS))])
    return {s: int(np.dot((v.transform([s]).toarray()[0] >= 1).astype(int), pw)) for s in strings}


def _layer_hash(name):
    return int(hashlib.sha256(str(name).encode("utf-8")).hexdigest(), 16) % 10 ** 8


def _features(r, prefix, masked=False):
    import nsb2p_pcap as P
    ps = P.protocols_string(r)
    full = np.char.add(prefix, ps)
    uniq = np.unique(full)
    bm = _proto_bitmask(uniq.tolist())
    hl = {s: _layer_hash(s.split(":")[-1].upper()) for s in uniq}      # pyshark highest_layer: last layer, upper case
    l4 = P.l4_present(r)
    tcp, udp, icmp = l4 & (r["proto"] == 6), l4 & (r["proto"] == 17), l4 & (r["proto"] == 1)
    X = np.zeros((len(r), N_FEAT), np.float64)
    X[:, 0] = r["ts"]; X[:, 1] = r["ip_len"]
    X[:, 2] = np.vectorize(hl.get, otypes=[np.float64])(full) if len(r) else 0
    X[:, 3] = r["ip_flags"]
    X[:, 4] = np.vectorize(bm.get, otypes=[np.float64])(full) if len(r) else 0
    X[tcp, 5] = r["tcp_len"][tcp]; X[tcp, 6] = r["tcp_ack"][tcp]; X[tcp, 7] = r["tcp_flags"][tcp]
    X[tcp, 8] = r["tcp_win"][tcp]; X[udp, 9] = r["udp_len"][udp]; X[icmp, 10] = r["icmp_type"][icmp]
    if masked:
        X[:, [1, 3, 5, 9]] = 0                # IP length, IP flags, TCP length, UDP length
    return X, tcp | udp | icmp


def extract_scenario(sim_dir, sid, view, tw, n, masked=False):
    import nsb2p_pcap as P
    cap, win = P.scenario_files(sim_dir, sid, view)
    role, a0, a1, kind = P.roles(win)
    prefix = "raw:" if view == "gateway" else "ppp:"
    return extract_packets(P.read(cap), sid, role, a0, a1, kind, prefix, tw, n, masked)


def extract_packets(packets, sid, role, a0, a1, kind, prefix, tw, n, masked=False, dtype=np.float64):
    """extract_scenario() on any iterable of packet arrays (nsb2p_pcap DTYPE, capture order), a role map and the
    frame.protocols prefix of the link layer. EXP18 (CIC-DDoS2019) passes its own reader; extract_scenario() is
    unchanged.

    Memory rewrite (2026-12-12, EXP18; outputs unchanged, verified against EXP17 content hashes and CIC segments):
    - packet counts per (flow, window) are kept only for the current window. A window start never decreases along the
      stream (checked: a window start at or below a pruned one raises), so a key of an earlier window is never
      looked up again; the earlier code kept every key of the capture and rebuilt a Series of all of them per chunk.
    - fragments are filled by scattering each kept packet to (fragment, position) instead of sorting copies of all
      kept packets; the relative time is computed per packet in float64 (as before: time minus the fragment's first
      time), then the row is cast once into F of `dtype`. dtype=np.float32 equals the float64 result cast with
      astype(np.float32) (EXP18 stores float32), without holding the float64 array."""
    import pandas as pd
    import nsb2p_pcap as P
    attackers = np.array(sorted(a for a, r in role.items() if r == "attacker"), np.uint32)
    kept, counts, cur, pruned = [], {}, None, -np.inf
    for r in packets:
        if masked:
            r = r[r["frag_off"] == 0]
            if not len(r): continue
        X, has_l4 = _features(r, prefix, masked)
        sport = np.where(has_l4, r["sport"], 0).astype(np.uint64); dport = np.where(has_l4, r["dport"], 0).astype(np.uint64)
        proto = np.where(has_l4, r["proto"], 0).astype(np.uint64)
        a = (r["src"].astype(np.uint64) << 16) | sport; b = (r["dst"].astype(np.uint64) << 16) | dport
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        # window start per packet (process_pcap): new window at the first packet after start + tw
        t = r["ts"]; ws = np.empty(len(t)); pos = 0
        if cur is None: cur = t[0]
        while pos < len(t):
            end = np.searchsorted(t, cur + tw, side="right")
            ws[pos:end] = cur; pos = end
            if pos < len(t): cur = t[pos]
        if ws.min() <= pruned:      # a window start went back to a pruned window: counts would differ, stop
            raise RuntimeError(f"{sid}: window start {ws.min()} <= pruned window {pruned}; pruning is not exact here")
        d = pd.DataFrame({"lo": lo, "hi": hi, "proto": proto, "ws": ws})
        rank = d.groupby(["lo", "hi", "proto", "ws"], sort=False).cumcount().values
        if counts:
            prev = pd.Series(counts)
            k = pd.MultiIndex.from_frame(d[["lo", "hi", "proto", "ws"]])
            rank = rank + prev.reindex(k).fillna(0).values.astype(np.int64)
        sel = rank < n
        if sel.any():
            s = d[sel].assign(src=r["src"][sel], dst=r["dst"][sel], sport=sport[sel], dport=dport[sel], ts=r["ts"][sel])
            kept.append((s, X[sel]))
        c = d.groupby(["lo", "hi", "proto", "ws"], sort=False).size()
        for key, v in c.items():
            counts[key] = min(counts.get(key, 0) + int(v), n)
        old = [key for key in counts if key[3] < cur]                      # later packets have ws >= cur
        if old:
            pruned = max(pruned, max(key[3] for key in old))
            for key in old: del counts[key]
        del d, X, c
    meta = pd.concat([m for m, _ in kept], ignore_index=True)
    X = np.concatenate([x for _, x in kept])
    del kept
    frag = meta.groupby(["lo", "hi", "proto", "ws"], sort=False).ngroup().values   # fragment id, order of first packet
    nf = int(frag.max()) + 1
    npk = np.bincount(frag, minlength=nf)
    pos = pd.Series(frag).groupby(frag).cumcount().values                       # position in capture order
    first_i = np.full(nf, len(frag), np.int64); np.minimum.at(first_i, frag, np.arange(len(frag)))
    last_i = np.zeros(nf, np.int64); np.maximum.at(last_i, frag, np.arange(len(frag)))
    X[:, 0] = X[:, 0] - X[first_i[frag], 0]                                     # relative time (float64)
    F = np.zeros((nf, n, N_FEAT), dtype)
    F[frag, pos] = X                                                            # padding stays 0
    del X, pos
    first = meta.iloc[first_i]
    is_att = np.isin(first.src.values, attackers) | np.isin(first.dst.values, attackers)
    keys = pd.DataFrame({"scenario_id": sid, "src": [P.ip_str(x) for x in first.src], "sport": first.sport.values,
                         "dst": [P.ip_str(x) for x in first.dst], "dport": first.dport.values,
                         "proto": first.proto.values, "window_start": first.ws.values, "packets": npk,
                         "label": is_att.astype(int), "first_ts": first.ts.values,
                         "last_ts": meta.ts.values[last_i]})
    return F, keys, dict(attack_start=a0, attack_stop=a1, attack_kind=kind)


def cmd_extract(a):
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    if a.jobs > 1:
        from joblib import Parallel, delayed
        Parallel(a.jobs)(delayed(_extract_write)(a, sid) for sid in ids)
    else:
        for sid in ids: _extract_write(a, sid)


def _extract_write(a, sid):
        dst = os.path.join(a.out, f"{sid}.npz")
        if os.path.exists(dst): return
        F, keys, info = extract_scenario(a.sim, sid, a.view, a.time_window, a.packets, a.masked)
        # no object arrays (no pickle): the h5 step runs in LUCID's environment with numpy 1.x
        recs = keys.to_records(index=False, column_dtypes={"scenario_id": "U160", "src": "U15", "dst": "U15"})
        np.savez_compressed(dst + ".tmp.npz", X=F, keys=recs,
                            info=np.array([str(info), a.view, str(a.time_window), str(a.packets),
                                           "masked" if a.masked else "raw"], dtype="U200"))
        os.replace(dst + ".tmp.npz", dst)
        print(sid, F.shape[0], "fragments,", int(keys.label.sum()), "attack", flush=True)


def cmd_h5(a):
    """Runs in LUCID's pinned environment (numpy, h5py; no pandas)."""
    import h5py
    sys.path.insert(0, os.path.join(REPO, "external/lucid"))
    from util_functions import static_min_max, normalize_and_padding      # LUCID's own normalization, unchanged
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    Xs, rows, names, tw, n, mode = [], [], None, None, None, None
    for sid in ids:
        z = np.load(sealed_guard.check(os.path.join(a.frag, f"{sid}.npz")))
        _, _, t, k, md = z["info"]; tw = tw or float(t); n = n or int(k); mode = mode or str(md)
        assert (float(t), int(k), str(md)) == (tw, n, mode), f"{sid}: inconsistent time window / packets / raw-masked"
        kk = z["keys"]; names = names or list(kk.dtype.names)
        Xs += [z["X"][i, :p] for i, p in enumerate(kk["packets"])]; rows += [tuple(x) for x in kk.tolist()]
    mins, maxs = static_min_max(time_window=tw)
    norm = np.array(normalize_and_padding(Xs, mins, maxs, n))
    y = np.array([r[names.index("label")] for r in rows], np.int64)
    os.makedirs(a.out, exist_ok=True)
    stem = f"{int(tw)}t-{n}n-{a.dataset_id}-dataset-{a.part}"
    with h5py.File(os.path.join(a.out, stem + ".hdf5"), "w") as f:
        f.create_dataset("set_x", data=norm); f.create_dataset("set_y", data=y)
    with open(os.path.join(a.out, stem + "-keys.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(names); w.writerows(rows)
    print(stem, mode, norm.shape, "attack share", round(float(y.mean()), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--sim", required=True); e.add_argument("--ids", required=True)
    e.add_argument("--out", required=True); e.add_argument("--view", default="gateway", choices=["gateway", "server"])
    e.add_argument("--time-window", type=float, default=10.0); e.add_argument("--packets", type=int, default=10)
    e.add_argument("--masked", action="store_true"); e.add_argument("--jobs", type=int, default=1)
    h = sp.add_parser("h5"); h.add_argument("--frag", required=True); h.add_argument("--ids", required=True)
    h.add_argument("--part", required=True, choices=["train", "val", "test"]); h.add_argument("--dataset-id", default="NSB2P")
    h.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_extract(a) if a.cmd == "extract" else cmd_h5(a)


if __name__ == "__main__":
    main()
