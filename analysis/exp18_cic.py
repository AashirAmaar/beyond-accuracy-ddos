#!/usr/bin/env python3
"""EXP18: CARD and its comparators on CIC-DDoS2019 packet captures (plan experiments/EXP18_public_data.md §1-§4,
pre-registered 2026-12-11; implementation note §6, committed before the run). Untrusted input: run with python -I.

    python3 -I analysis/exp18_cic.py --out <run> segments --timeline <dir> --data <drive dir>
    python3 -I analysis/exp18_cic.py --out <run> extract  --data <drive dir> [--jobs 2]
    python3 -I analysis/exp18_cic.py --out <run> units    --data <drive dir>
    python3 -I analysis/exp18_cic.py --out <run> sample   --data <drive dir>
    python3 -I analysis/exp18_cic.py --out <run> fit      --data <drive dir> --method CARD|RF-history|RF|LUCID --seed S
    python3 -I analysis/exp18_cic.py --out <run> report

Data: the CIC-DDoS2019 PCAP archives (01-12: 4 zips, 819 rotated captures; 03-11: 1 zip, 146), read as streams from the
zips (nothing unzipped). Only packets to or from the day's victim are kept (the NS3-DDoSBench v3 gateway capture holds
exactly the packets to or from the server); the victim address is rewritten to nsb2p_common.SERVER so that the frozen
CARD code (which takes the server address from there) runs unchanged. Addresses are never inputs.

Time: capture timestamps are UTC; the UNB schedule and the CSV timestamps are local time, UTC-4 on 01-12 (1 Dec 2018)
and UTC-3 on 03-11 (3 Nov 2018) (fixed from the data: first packet vs first CSV flow, and the attacker's onsets).
Time inside a day is seconds from the day's origin (floor of its first packet), so window k = [k, k+1) s.

Segments ("scenarios"): each day's pre-registered span is cut at minute marks into segments of at most SEG_PKTS
victim packets (60 s to 1800 s); a segment is extracted from WARM s before its start to TAIL s after its end, and only
windows inside [start, end) are kept, so every kept window has its 2 s of history, CARD's 4-s state and the RTT
horizon (3 s) complete. Per segment: capture_features tables (*_gateway_{bins100,flow1s,win1s}.parquet), CARD v2
elements (card_v2.elements: RF-history's inputs + HS + RESP + COH), LUCID fragments (1 s, 10 packets, raw).

Units (plan §2): (source host -> victim, 1-s window) with >= 1 datagram; attack iff the source is 172.16.0.5 and the
window lies in a published attack interval (UNB schedule, local time); attacker windows outside every interval are
excluded and counted. Roles: 01-12 -> train, or val when the window is in the last 20% (by time) of its attack
interval or benign span (the span between attack intervals); 03-11 -> test.
Training rows (all detectors): for sampling seed s, at most 1,000 elements per class and capture file among the
train-role units' elements (numpy default_rng([s, file index, class])). Scores: unit = max over its elements; -inf
without an element.
"""
import argparse, glob, json, os, sys, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import nsb2p_common as N  # noqa: E402
import nsb2p_pcap as P  # noqa: E402

N.CLS.setdefault("benign", "benign")          # CIC benign hosts: one benign class (NSB's classes unchanged)
SEEDS = [42, 123, 456, 789, 1024]
ATTACKER = "172.16.0.5"
DAYS = {
    "0112": {"dir": "01-12", "victim": "192.168.50.1", "utc_offset_h": -4, "date": "2018-12-01", "span": ("10:00", "17:15"),
             "schedule": [("NTP", "10:35", "10:45"), ("DNS", "10:52", "11:05"), ("LDAP", "11:22", "11:32"),
                          ("MSSQL", "11:36", "11:45"), ("NetBIOS", "11:50", "12:00"), ("SNMP", "12:12", "12:23"),
                          ("SSDP", "12:27", "12:37"), ("UDP", "12:45", "13:09"), ("UDP-Lag", "13:11", "13:15"),
                          ("WebDDoS", "13:18", "13:29"), ("SYN", "13:29", "13:34"), ("TFTP", "13:35", "17:15")]},
    "0311": {"dir": "03-11", "victim": "192.168.50.4", "utc_offset_h": -3, "date": "2018-11-03", "span": ("09:15", "17:35"),
             "schedule": [("PortMap", "09:43", "09:51"), ("NetBIOS", "10:00", "10:09"), ("LDAP", "10:21", "10:30"),
                          ("MSSQL", "10:33", "10:42"), ("UDP", "10:53", "11:03"), ("UDP-Lag", "11:14", "11:24"),
                          ("SYN", "11:28", "17:35")]},
}
ROLE_DAY = {"0112": "train", "0311": "test"}
SEG_PKTS, SEG_MIN, SEG_MAX, WARM, TAIL = 2_000_000, 60, 1800, 30, 4
SPLIT_FW, SPLIT_S, SPLIT_S2 = 2_000_000, 10, 5    # plan §6a (2026-12-12): > 2 M flow-windows -> 10-s pieces; a piece over the cap -> 5-s
PER_CLASS, VAL_FRAC = 1000, 0.20
TW, NPK = 1, 10                                  # LUCID: 1-s time window, 10 packets (EXP17/EXP19)
CARD_CFG = os.path.join(REPO, "results/2026-12-01_EXP19_final_card_v2_calib_none/card_v2_calib_none_config.json")
LUCID_CFG = os.path.join(REPO, "results/2026-11-27_EXP17_tune_lucid_r2/LUCID_masked/selection.json")
TAB_CFG = {"RF-history": os.path.join(REPO, "results/2026-11-27_EXP17_tune_RF-history_r2/RF-history_nolen/selection.json"),
           "RF": os.path.join(REPO, "results/2026-11-27_EXP17_tune_RF_r2/RF_nolen/selection.json")}
LUCID_PY = os.path.join(REPO, "external/lucid/.venv/bin/python")


DRIVE, DRIVE_DEV = "/mnt/jesis", "/dev/sda1"


def check_drive(a):
    """Stop unless the external drive is mounted (author 2026-12-12, after the 14:46 USB disconnect): with the drive
    gone, /mnt/jesis is a plain folder on the root disk, and nothing may be read from or written to it."""
    if not os.path.realpath(a.data).startswith(DRIVE + "/"):
        return
    src = [l.split()[l.split().index("-") + 2] for l in open("/proc/self/mountinfo") if l.split()[4] == DRIVE]
    if src != [DRIVE_DEV]:
        raise SystemExit(f"[exp18] {DRIVE} is not {DRIVE_DEV} (mount sources: {src}); stopping")


def work(a):
    """Large outputs of a run on the external drive: <data>/work/<run folder name>/{feat,frag,elem,sample}."""
    return os.path.join(a.data, "work", os.path.basename(os.path.normpath(a.out)))


# ------------------------------------------------------------------ time
def epoch_local(day, hhmm):
    """Epoch seconds (UTC) of a local wall-clock time on the day."""
    d = DAYS[day]
    t = pd.Timestamp(f"{d['date']} {hhmm}:00", tz="UTC").timestamp()
    return t - d["utc_offset_h"] * 3600


def members(data, day):
    """(zip path, member name, index) of a day's captures in time order (numeric suffix)."""
    out = []
    for z in sorted(glob.glob(os.path.join(data, DAYS[day]["dir"], "*.zip"))):
        for i in zipfile.ZipFile(z).infolist():
            out.append((z, i.filename, int(i.filename.rsplit("_", 1)[1])))
    out.sort(key=lambda x: x[2])
    assert [m[2] for m in out] == list(range(len(out))), f"{day}: capture files not contiguous"
    return out


# ------------------------------------------------------------------ reading
def _parse_eth(buf, victim, server):
    """Whole Ethernet (linktype 1) records in buf -> (nsb2p_pcap.DTYPE array of the IPv4 packets to or from the victim,
    with the victim rewritten to server; bytes consumed). Field extraction as nsb2p_pcap._parse (link offset 14)."""
    n, o, offs = len(buf), 0, []
    mv = memoryview(buf)
    while o + 16 <= n:
        incl = int.from_bytes(mv[o + 8:o + 12], "little")
        if o + 16 + incl > n:
            break
        offs.append(o); o += 16 + incl
    if not offs:
        return np.zeros(0, P.DTYPE), o
    b = np.frombuffer(buf, np.uint8)
    off = np.asarray(offs, np.int64)
    caplen = (b[off + 8].astype(np.int64) | (b[off + 9].astype(np.int64) << 8) | (b[off + 10].astype(np.int64) << 16)
              | (b[off + 11].astype(np.int64) << 24))
    et = (caplen >= 34) & (((b[off + 28].astype(np.int64) << 8) | b[off + 29]) == 0x0800)
    off = off[et]
    ip = off + 30
    u32 = lambda p: (b[p].astype(np.uint32) << 24) | (b[p + 1].astype(np.uint32) << 16) | (b[p + 2].astype(np.uint32) << 8) | b[p + 3]
    src, dst = u32(ip + 12), u32(ip + 16)
    keep = (src == victim) | (dst == victim)
    sel = [x for x in off[keep].tolist()]
    if not sel:
        return np.zeros(0, P.DTYPE), o
    # rebuild a DLT_RAW buffer view is costly; instead reuse nsb2p_pcap._parse on the records with a 14-byte link
    # offset: _parse walks records itself, so hand it only the kept records, concatenated
    parts = [buf[x:x + 16 + int.from_bytes(mv[x + 8:x + 12], "little")] for x in sel]
    r, used = P._parse(b"".join(parts), 14)
    assert len(r) == len(sel)
    r["src"][r["src"] == victim] = server; r["dst"][r["dst"] == victim] = server
    return r, o


def read_day(data, day, mem, t0, t1, origin, stats=None):
    """Yield packet arrays (capture order) of the day with t0 <= epoch < t1 from the captures `mem` (indices), times
    relative to origin. A truncated last record of a capture is dropped and counted (stats['trunc'])."""
    d = DAYS[day]
    victim, server = P.ip_int(d["victim"]), P.ip_int(N.SERVER)
    ms = members(data, day)
    for i in mem:
        z, name, _ = ms[i]
        with zipfile.ZipFile(z) as zf, zf.open(name) as f:
            g = f.read(24)
            assert g[:4] == b"\xd4\xc3\xb2\xa1" and int.from_bytes(g[20:24], "little") == 1, name
            rest = b""
            while True:
                data_ = f.read(64 << 20)
                buf = rest + data_
                if not buf:
                    break
                r, used = _parse_eth(buf, victim, server)
                rest = buf[used:]
                if len(r):
                    r = r[(r["ts"] >= t0) & (r["ts"] < t1)]
                    if len(r):
                        r["ts"] -= origin
                        yield r
                if not data_:
                    if stats is not None and rest: stats["trunc"] = stats.get("trunc", 0) + 1
                    break


def role_map():
    class R(dict):
        def get(self, k, default=None):
            return dict.get(self, k, "benign")
    return R({P.ip_int(ATTACKER): "attacker", P.ip_int(N.SERVER): "server"})


# ------------------------------------------------------------------ stage: segments
def cmd_segments(a):
    """Segment table from the timeline pass (per capture: first/last time; per minute: packet counts)."""
    rows, mrows = [], []
    for day, d in DAYS.items():
        ms = members(a.data, day)
        info = [json.load(open(os.path.join(a.timeline, f"{name}.json"))) for _, name, _ in ms]
        first = np.array([x["first"] for x in info]); last = np.array([x["last"] for x in info])
        origin = float(np.floor(first[0]))
        for (z, name, i), x in zip(ms, info):
            mrows.append({"day": day, "member": i, "name": name, "zip": os.path.basename(z), "first": x["first"], "last": x["last"],
                          "packets": x["packets"], "trunc_bytes": x["trunc_bytes"]})
        per_min = {}
        for _, name, _ in ms:
            t = pd.read_csv(os.path.join(a.timeline, f"{name}.csv"))
            for mn, c in zip(t.minute, t[["att_tcp", "att_udp", "att_other", "benign_to_v", "from_v"]].sum(axis=1)):
                per_min[mn] = per_min.get(mn, 0) + int(c)
        s0, s1 = epoch_local(day, d["span"][0]), epoch_local(day, d["span"][1])
        s0, s1 = max(s0, np.ceil(first[0]) + WARM), min(s1, np.floor(last.max()) - TAIL)
        cuts, t, acc = [s0], s0, 0
        while t < s1:
            acc += per_min.get(int(t // 60), 0)
            nt = min((t // 60 + 1) * 60, s1)
            if (acc >= SEG_PKTS and nt - cuts[-1] >= SEG_MIN) or nt - cuts[-1] >= SEG_MAX:
                cuts.append(nt); acc = 0
            t = nt
        if cuts[-1] < s1: cuts.append(s1)
        for j, (u0, u1) in enumerate(zip(cuts[:-1], cuts[1:])):
            r0, r1 = u0 - WARM, u1 + TAIL
            mem = [int(i) for i in np.flatnonzero((last >= r0) & (first < r1))]
            rows.append({"day": day, "sid": f"cic_{day}_s{j:03d}", "origin": origin, "start": int(round(u0 - origin)),
                         "end": int(round(u1 - origin)), "read_from": r0, "read_to": r1, "members": " ".join(map(str, mem))})
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "segments.csv"), index=False)
    pd.DataFrame(mrows).to_csv(os.path.join(a.out, "members.csv"), index=False)
    S = pd.DataFrame(rows)
    print(S.groupby("day").agg(segments=("sid", "size"), seconds=("end", lambda e: int((e - S.loc[e.index, "start"]).sum()))))


# ------------------------------------------------------------------ stage: extract
# ------------------------------------------------------------------ stage: flowcount, split (plan §6a)
def cmd_flowcount(a):
    """Approximate flow-windows of every segment over its whole read span: distinct (unordered address:port pair,
    protocol, 1-s second) per 64-MB chunk, summed (a slight overcount at chunk edges). Counts only: no labels, no
    roles, no detector. Resumable: flow_windows.csv is appended per segment."""
    S = pd.read_csv(os.path.join(a.out, "segments_base.csv" if os.path.exists(os.path.join(a.out, "segments_base.csv")) else "segments.csv"), dtype={"day": str})
    out = os.path.join(a.out, "flow_windows.csv")
    seen = set(pd.read_csv(out).sid) if os.path.exists(out) else set()
    if not seen: open(out, "w").write("sid,day,seconds,packets_read,flow_windows\n")
    for sg in S.itertuples():
        if sg.sid in seen: continue
        check_drive(a)
        pk = fw = 0
        for r in read_day(a.data, sg.day, [int(x) for x in str(sg.members).split()], sg.read_from, sg.read_to, sg.origin):
            x = (r["src"].astype(np.uint64) << 16) | r["sport"].astype(np.uint64)
            y = (r["dst"].astype(np.uint64) << 16) | r["dport"].astype(np.uint64)
            d = pd.DataFrame({"lo": np.minimum(x, y), "hi": np.maximum(x, y), "p": r["proto"], "w": np.floor(r["ts"]).astype(np.int64)})
            pk += len(d); fw += len(d.drop_duplicates())
        with open(out, "a") as f: f.write(f"{sg.sid},{sg.day},{sg.end - sg.start},{pk},{fw}\n")
        print(f"{sg.sid}: {pk} packets, {fw} flow-windows", flush=True)


def _pieces(seg, length, M, suffix):
    """Rows of `seg` cut into pieces of `length` s (the last one may be shorter), each read with the warm-up and the
    tail, members from members.csv as in cmd_segments."""
    m = M[M.day == seg.day]
    rows = []
    for k, u0 in enumerate(range(int(seg.start), int(seg.end), length)):
        u1 = min(u0 + length, int(seg.end))
        r0, r1 = seg.origin + u0 - WARM, seg.origin + u1 + TAIL
        mem = [int(i) for i in m[(m["last"] >= r0) & (m["first"] < r1)].member]
        rows.append({"day": seg.day, "sid": f"{seg.sid}{suffix}{k:03d}", "origin": seg.origin, "start": u0, "end": u1,
                     "read_from": r0, "read_to": r1, "members": " ".join(map(str, mem)), "split_from": seg.sid, "piece_s": length})
    return rows


def cmd_split(a):
    """Plan §6a: a segment with more than SPLIT_FW flow-windows is replaced by SPLIT_S-s pieces, on both days alike.
    segments_base.csv keeps the table of cmd_segments."""
    base = os.path.join(a.out, "segments_base.csv")
    if not os.path.exists(base): os.replace(os.path.join(a.out, "segments.csv"), base)
    S = pd.read_csv(base, dtype={"day": str}); M = pd.read_csv(os.path.join(a.out, "members.csv"), dtype={"day": str})
    FW = pd.read_csv(os.path.join(a.out, "flow_windows.csv")).set_index("sid").flow_windows
    assert set(S.sid) <= set(FW.index), "split: flow count missing for some segments"
    rows = []
    for sg in S.itertuples():
        if FW[sg.sid] > SPLIT_FW: rows += _pieces(sg, SPLIT_S, M, "p")
        else: rows.append({**sg._asdict(), "split_from": "", "piece_s": 0})
    T = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    T.to_csv(os.path.join(a.out, "segments.csv"), index=False)
    sp = S[S.sid.map(FW) > SPLIT_FW]
    print(f"split: {len(sp)} of {len(S)} segments over {SPLIT_FW} flow-windows -> {(T.split_from != '').sum()} pieces of {SPLIT_S} s;"
          f" {len(T)} segments in all", flush=True)
    print(sp.groupby("day").size().to_string(), flush=True)


PHASES = ("card", "lucid", "elem")


def _extract_phase(a, seg, phase):
    """One phase of a segment's extraction, run in its own process (_extract_one). Writes <sid>.<phase>.json last.
    card: capture_features tables; lucid: LUCID fragments; elem: CARD v2 elements of the segment's own windows."""
    import resource
    feat, frag = os.path.join(work(a), "feat"), os.path.join(work(a), "frag")
    check_drive(a)
    mem = [int(x) for x in str(seg.members).split()]
    role = role_map()
    res = {}
    if phase == "card":
        import capture_features as C
        stats, n = {}, [0]

        def stream():
            for r in read_day(a.data, seg.day, mem, seg.read_from, seg.read_to, seg.origin, stats):
                n[0] += len(r)
                yield r
        b, w, p = C.extract_packets(stream(), seg.sid, role, np.nan, np.nan, "cic", "gateway")
        b.to_parquet(os.path.join(feat, f"{seg.sid}_gateway_bins100.parquet"), index=False)
        p.to_parquet(os.path.join(feat, f"{seg.sid}_gateway_win1s.parquet"), index=False)
        w.to_parquet(os.path.join(feat, f"{seg.sid}_gateway_flow1s.parquet"), index=False)
        res = {"packets": int(n[0]), "flow_windows": len(w), "trunc": stats.get("trunc", 0)}
    elif phase == "lucid":
        import lucid_adapter as L
        F, keys, _ = L.extract_packets(read_day(a.data, seg.day, mem, seg.read_from, seg.read_to, seg.origin), seg.sid,
                                       role, np.nan, np.nan, "cic", "eth:ethertype:", TW, NPK, False,
                                       dtype=np.float32)      # = the float64 fragments cast to float32 (adapter doc)
        recs = keys.to_records(index=False, column_dtypes={"scenario_id": "U40", "src": "U15", "dst": "U15"})
        del keys
        np.savez(os.path.join(frag, f"{seg.sid}.npz"), X=F, keys=recs,
                 info=np.array([str({}), "gateway", str(TW), str(NPK), "raw"], dtype="U200"))
        res = {"fragments": len(F)}
    else:
        import card_v2 as V
        e = V.elements(feat, seg.sid)
        e = e[(e.win >= seg.start) & (e.win < seg.end)]
        e.to_parquet(os.path.join(work(a), "elem", f"{seg.sid}.parquet"), index=False)
        res = {"elements": len(e)}
    res["maxrss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10
    json.dump(res, open(os.path.join(feat, f"{seg.sid}.{phase}.json"), "w"))


def _extract_one(a, seg):
    """A segment in three processes (card, lucid, elem; 2026-12-12, after OOM kills): each phase starts with a fresh
    heap. The segment is streamed from the zips by each extractor; nothing else changes (same packets, same order,
    same extractors). A phase without its marker is redone; <sid>.done (same fields as before) is written last."""
    import subprocess
    feat = os.path.join(work(a), "feat")
    check_drive(a)
    done = os.path.join(feat, f"{seg.sid}.done")
    if os.path.exists(done):
        return json.load(open(done))
    out = {"sid": seg.sid}
    for ph in PHASES:
        m = os.path.join(feat, f"{seg.sid}.{ph}.json")
        if not os.path.exists(m):
            rc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--out", a.out, "--data", a.data,
                                 "extract_phase", "--only", seg.sid, "--phase", ph]).returncode
            if rc == -9:                 # killed at the unit's memory cap (the phase process is the large one)
                return {"sid": seg.sid, "killed": ph}
            if rc != 0:
                raise SystemExit(f"[exp18] {seg.sid} {ph}: exit {rc}")
        out[ph] = json.load(open(m))
    res = {"sid": seg.sid, "packets": out["card"]["packets"], "flow_windows": out["card"]["flow_windows"],
           "fragments": out["lucid"]["fragments"], "trunc": out["card"]["trunc"], "elements": out["elem"]["elements"]}
    json.dump(res, open(done, "w"))
    return res


def cmd_extract_phase(a):
    S = pd.read_csv(os.path.join(a.out, "segments.csv"), dtype={"day": str})
    seg = next(S[S.sid == a.only].itertuples())
    _extract_phase(a, seg, a.phase)


def cmd_extract(a):
    from joblib import Parallel, delayed
    for d in ("feat", "frag", "elem"): os.makedirs(os.path.join(work(a), d), exist_ok=True)
    import capture_features as C
    C.write_columns(os.path.join(work(a), "feat"))
    S = pd.read_csv(os.path.join(a.out, "segments.csv"), dtype={"day": str}, keep_default_na=False)
    if a.only: S = S[S.sid.isin(a.only.split(","))]
    S = S.sort_values("members", key=lambda m: -m.astype(str).str.count(" ")).reset_index(drop=True)   # heavy first
    feat = os.path.join(work(a), "feat")
    while True:
        res = Parallel(a.jobs, backend="threading", verbose=5)(delayed(_extract_one)(a, s) for s in S.itertuples())
        killed = [r for r in res if "killed" in r]
        if not killed or a.only:
            break
        # plan §6a: a 10-s piece killed at the cap -> 5-s pieces (same rule); anything else killed -> stop
        T = pd.read_csv(os.path.join(a.out, "segments.csv"), dtype={"day": str}, keep_default_na=False)
        M = pd.read_csv(os.path.join(a.out, "members.csv"), dtype={"day": str})
        log = os.path.join(a.out, "resplit.csv")
        for r in killed:
            row = T[T.sid == r["sid"]].iloc[0]
            if int(row.piece_s or 0) != SPLIT_S:
                raise SystemExit(f"[exp18] {r['sid']} (piece_s={row.piece_s}) killed at the cap in {r['killed']}: stop (plan §6a)")
            new = pd.DataFrame(_pieces(row, SPLIT_S2, M, "h"))
            new["split_from"] = row.split_from
            i = T.index[T.sid == r["sid"]][0]
            T = pd.concat([T.iloc[:i], new, T.iloc[i + 1:]], ignore_index=True)
            for d in ("feat", "frag", "elem"):
                for f in glob.glob(os.path.join(work(a), d, f"{r['sid']}[._]*")): os.remove(f)
            pd.DataFrame([{"sid": r["sid"], "killed_in": r["killed"], "replaced_by": " ".join(new.sid)}]).to_csv(
                log, mode="a", header=not os.path.exists(log), index=False)
            print(f"resplit: {r['sid']} killed in {r['killed']} -> {list(new.sid)}", flush=True)
        T.to_csv(os.path.join(a.out, "segments.csv"), index=False)
        S = T.sort_values("members", key=lambda m: -m.astype(str).str.count(" ")).reset_index(drop=True)
    if any("killed" in r for r in res):
        raise SystemExit(f"[exp18] killed at the cap: {[r for r in res if 'killed' in r]}")
    pd.DataFrame(res).to_csv(os.path.join(a.out, "extract.csv"), index=False)
    pd.DataFrame([{"sid": r["sid"], "phase": ph, "maxrss_mib": json.load(open(os.path.join(feat, f"{r['sid']}.{ph}.json")))["maxrss_mib"]}
                  for r in res for ph in PHASES]).to_csv(os.path.join(a.out, "extract_maxrss.csv"), index=False)


# ------------------------------------------------------------------ stage: units
def intervals(day, origin):
    """Attack intervals and benign spans of the day's span: (name, kind, a, b) in day seconds, half-open."""
    d = DAYS[day]
    s0, s1 = epoch_local(day, d["span"][0]) - origin, epoch_local(day, d["span"][1]) - origin
    att = sorted((n, epoch_local(day, x) - origin, epoch_local(day, y) - origin) for n, x, y in d["schedule"])
    att.sort(key=lambda r: r[1])
    out, t = [], s0
    for n, x, y in att:
        if x > t: out.append((f"benign_{len(out)}", "benign", t, x))
        out.append((n, "attack", x, y)); t = max(t, y)
    if t < s1: out.append((f"benign_{len(out)}", "benign", t, s1))
    return out


def cmd_units(a):
    S = pd.read_csv(os.path.join(a.out, "segments.csv"), dtype={"day": str}); M = pd.read_csv(os.path.join(a.out, "members.csv"), dtype={"day": str})
    feat = os.path.join(work(a), "feat")
    U = []
    done = [os.path.exists(os.path.join(feat, f"{x}.done")) for x in S.sid]
    print(f"segments extracted: {sum(done)} of {len(S)}", flush=True)
    if not a.smoke: assert all(done), "units: not every segment is extracted"
    for seg in S[done].itertuples():
        f = pd.read_parquet(os.path.join(feat, f"{seg.sid}_gateway_flow1s.parquet"), columns=["src", "src_role", "dst_role", "win", "label"])
        f = f[(f.dst_role == "server") & (f.win >= seg.start) & (f.win < seg.end)]
        u = f.groupby(["src", "win"], sort=True).agg(label=("label", "max"), src_role=("src_role", "first")).reset_index()
        u.insert(0, "scenario_id", seg.sid); u["day"] = seg.day; u["origin"] = seg.origin
        U.append(u)
    U = pd.concat(U, ignore_index=True)
    rows = []
    for day, g in U.groupby("day"):
        origin = g.origin.iloc[0]
        iv = intervals(day, origin)
        lo = np.array([x[2] for x in iv]); hi = np.array([x[3] for x in iv])
        j = np.searchsorted(lo, g.win.to_numpy(), side="right") - 1
        ok = (j >= 0) & (g.win.to_numpy() < hi[np.clip(j, 0, None)])
        name = np.where(ok, np.array([x[0] for x in iv], object)[np.clip(j, 0, None)], "outside")
        kind = np.where(ok, np.array([x[1] for x in iv], object)[np.clip(j, 0, None)], "outside")
        att = (g.src_role == "attacker").to_numpy()
        y = np.where(att & (kind == "attack"), 1, 0)
        excl = att & (kind != "attack")
        role = np.full(len(g), ROLE_DAY[day], object)
        if ROLE_DAY[day] == "train":
            cut = lo + (1 - VAL_FRAC) * (hi - lo)
            role = np.where(ok & (g.win.to_numpy() >= cut[np.clip(j, 0, None)]), "val", "train")
        role = np.where(excl, "excluded", role)
        mt = M[M.day == day].sort_values("member")
        mem = np.searchsorted(mt["first"].to_numpy() - origin, g.win.to_numpy() + 0.5, side="right") - 1
        rows.append(g.assign(y=y, cls=np.where(excl, "attacker_outside", np.where(y == 1, "attack", "benign")), interval=name, kind=kind, role=role,
                             member=np.clip(mem, 0, None)))
    U = pd.concat(rows, ignore_index=True).drop(columns=["label"])
    U.to_parquet(os.path.join(a.out, "units.parquet"), index=False)
    c = U.groupby(["day", "role", "cls"]).size().rename("units").reset_index()
    c.to_csv(os.path.join(a.out, "unit_counts.csv"), index=False)
    U.groupby(["day", "interval", "role", "cls"]).size().rename("units").reset_index().to_csv(os.path.join(a.out, "unit_counts_interval.csv"), index=False)
    print(c.to_string(index=False))


# ------------------------------------------------------------------ stage: sample (training rows, all seeds)
def _load_units(a):
    return pd.read_parquet(os.path.join(a.out, "units.parquet"))


def _seg_rows(a, sid, u):
    """Elements and LUCID fragments of one 01-12 segment joined to its train / val units (unit labels, member, role).
    Fragments map to the unit of their first packet's window."""
    e = pd.read_parquet(os.path.join(work(a), "elem", f"{sid}.parquet"), columns=["src", "win"])
    e = e.reset_index().merge(u, on=["src", "win"], how="inner").set_index("index").sort_index()
    z = np.load(os.path.join(work(a), "frag", f"{sid}.npz"))
    k = z["keys"]; src, dst = k["src"].astype(str), k["dst"].astype(str)
    f = pd.DataFrame({"src": np.where(src == N.SERVER, dst, src), "win": np.floor(k["first_ts"]).astype(int)})
    f = f.reset_index().merge(u, on=["src", "win"], how="inner").set_index("index").sort_index()
    return e, f


def _pick(counts, seed):
    """counts: DataFrame (what, member, cls, n) summed over segments -> {(what, member, cls): sorted chosen global
    positions}; at most PER_CLASS per (member, class), rng default_rng([seed, member, class])."""
    out = {}
    for r in counts.itertuples():
        rng = np.random.default_rng([seed, int(r.member), 0 if r.cls == "benign" else 1])
        out[(r.what, r.member, r.cls)] = np.sort(rng.choice(r.n, min(PER_CLASS, r.n), replace=False))
    return out


def cmd_sample(a):
    """Exact draw without holding a day in memory: pass 1 counts rows per (set, member, class) in segment order;
    the draw picks global positions; pass 2 collects the picked rows. Sets: elements of train units (CARD, RF-history,
    RF), LUCID fragments of train units (fit) and of val units (early stopping)."""
    U = _load_units(a); S = pd.read_csv(os.path.join(a.out, "segments.csv"), dtype={"day": str})
    sids = [x for x in S[S.day == "0112"].sid if os.path.exists(os.path.join(work(a), "feat", f"{x}.done"))]
    cols = ["src", "win", "y", "cls", "member", "role"]
    uu = {sid: g[cols] for sid, g in U[U.role.isin(["train", "val"])].groupby("scenario_id")}
    sets = lambda e, f: {"elem_train": e[e.role == "train"], "frag_train": f[f.role == "train"], "frag_val": f[f.role == "val"]}
    cnt = []
    for sid in sids:
        if sid not in uu: continue
        e, f = _seg_rows(a, sid, uu[sid])
        for w, d in sets(e, f).items():
            for (m, c), n in d.groupby(["member", "cls"]).size().items(): cnt.append((sid, w, m, c, n))
    C = pd.DataFrame(cnt, columns=["sid", "what", "member", "cls", "n"])
    C.to_csv(os.path.join(a.out, "sample_population.csv"), index=False)
    tot = C.groupby(["what", "member", "cls"], sort=True).n.sum().reset_index()
    picks = {s: _pick(tot, s) for s in SEEDS}
    off = {}                                   # (sid, what, member, cls) -> position of the segment's first row
    for (w, m, c), g in C.groupby(["what", "member", "cls"], sort=True):
        o = 0
        for r in g.itertuples():               # C is in segment order
            off[(r.sid, w, m, c)] = o; o += r.n
    out = {s: {w: [] for w in ("elem_train", "frag_train", "frag_val")} for s in SEEDS}
    ecols = None
    for sid in sids:
        if sid not in uu: continue
        e, f = _seg_rows(a, sid, uu[sid])
        E_ = None; z = None
        for w, d in sets(e, f).items():
            for (m, c), g in d.groupby(["member", "cls"], sort=False):
                o = off[(sid, w, m, c)]
                for s in SEEDS:
                    p = picks[s][(w, m, c)]; p = p[(p >= o) & (p < o + len(g))] - o
                    if not len(p): continue
                    idx = g.index.to_numpy()[p]
                    if w == "elem_train":
                        if E_ is None: E_ = pd.read_parquet(os.path.join(work(a), "elem", f"{sid}.parquet"))
                        out[s][w].append(E_.iloc[idx].drop(columns=["y", "cls"]).assign(y=g.y.to_numpy()[p], cls=g.cls.to_numpy()[p], member=m))
                    else:
                        if z is None:           # each array read once per segment (an npz access re-reads it)
                            z = np.load(os.path.join(work(a), "frag", f"{sid}.npz")); z = (z["X"], z["keys"])
                        out[s][w].append((z[0][idx], z[1][idx], g.y.to_numpy()[p]))
    os.makedirs(os.path.join(work(a), "sample"), exist_ok=True)
    stats = []
    for s in SEEDS:
        E_ = pd.concat(out[s]["elem_train"], ignore_index=True)
        E_.to_parquet(os.path.join(work(a), "sample", f"elem_train_s{s}.parquet"), index=False)
        stats.append({"seed": s, "what": "elem_train", "attack": int((E_.y == 1).sum()), "benign": int((E_.y == 0).sum())})
        for w in ("frag_train", "frag_val"):
            X = np.concatenate([x for x, _, _ in out[s][w]]); K = np.concatenate([k for _, k, _ in out[s][w]]).copy()
            K["label"] = np.concatenate([y for _, _, y in out[s][w]])          # unit labels (published intervals)
            np.savez(os.path.join(work(a), "frag", f"lucid_{w[5:]}_s{s}.npz"), X=X, keys=K,
                     info=np.array([str({}), "gateway", str(TW), str(NPK), "raw"], dtype="U200"))
            stats.append({"seed": s, "what": w, "attack": int((K["label"] == 1).sum()), "benign": int((K["label"] == 0).sum())})
    pd.DataFrame(stats).to_csv(os.path.join(a.out, "sample_counts.csv"), index=False)
    print(pd.DataFrame(stats).to_string(index=False))


# ------------------------------------------------------------------ stage: fit + score
def _targets(a, U):
    """role -> (unit table, segment ids): val units of 01-12, test units of 03-11."""
    out = {}
    for r in ("val", "test"):
        u = U[U.role == (r if not (a.smoke and r == "test") else "val")].reset_index(drop=True)   # smoke: no 03-11
        out[r] = (u, sorted(u.scenario_id.unique()))
    return out


def _unit_max(u, keys, score):
    import nsb2p_eval as E
    return E.unit_max(u, keys, score)


def cmd_fit(a):
    U = _load_units(a)
    T = _targets(a, U)
    os.makedirs(os.path.join(a.out, "scores"), exist_ok=True)
    elem = os.path.join(work(a), "elem")
    if a.method == "LUCID":
        return _fit_lucid(a, T)
    import card_v2 as V
    import nsb2p_tabular as TB
    from common import deterministic
    tr = pd.read_parquet(os.path.join(work(a), "sample", f"elem_train_s{a.seed}.parquet"))
    if a.method == "CARD":
        cfg = json.load(open(CARD_CFG)); cols = cfg["columns"]
        import card_train as CT
        m = CT.hgb(cfg["hgb"])
    else:
        cols = V.RF_COLS if a.method == "RF-history" else TB.xcols("RF", "nolen", V.FEAT)
        m = TB.build(a.method, json.load(open(TAB_CFG[a.method]))["config"])
    m.fit(tr[cols].to_numpy(np.float32), tr.y.to_numpy())
    m = deterministic(m)
    meta = {"method": a.method, "seed": a.seed, "columns": len(cols), "n_train": len(tr), "attack": int(tr.y.sum())}
    for r, (u, sids) in T.items():
        keys, sc = [], []
        for sid in sids:
            e = pd.read_parquet(os.path.join(elem, f"{sid}.parquet"), columns=["scenario_id", "src", "win"] + cols)
            uu = u[u.scenario_id == sid][["src", "win"]]
            e = e.merge(uu, on=["src", "win"], how="inner")
            if not len(e): continue
            keys.append(e[["scenario_id", "src", "win"]])
            X = e[cols].to_numpy(np.float32)
            sc.append(np.concatenate([m.predict_proba(X[i:i + 500_000])[:, 1] for i in range(0, len(X), 500_000)]))
        s = _unit_max(u, pd.concat(keys, ignore_index=True), np.concatenate(sc))
        np.savez(os.path.join(a.out, "scores", f"{a.method}__s{a.seed}__{r}.npz"), score=s)
        meta[f"elements_{r}"] = int(sum(len(x) for x in sc))
    json.dump(meta, open(os.path.join(a.out, "scores", f"{a.method}__s{a.seed}.json"), "w"))
    print(meta, flush=True)


def _fit_lucid(a, T):
    import subprocess, tempfile
    frag = os.path.join(work(a), "frag")
    cfg = json.load(open(LUCID_CFG))["config"]
    with tempfile.TemporaryDirectory(dir=os.path.join(work(a))) as tmp:
        w = lambda name, ids: (open(os.path.join(tmp, name), "w").write("\n".join(ids) + "\n"), os.path.join(tmp, name))[1]
        specs = []
        for r, (u, sids) in T.items():
            for sid in sids: specs.append(f"{r}__{sid}={w(f'{r}__{sid}.txt', [sid])}")
        cmd = [LUCID_PY, os.path.join(HERE, "baselines", "lucid_run.py"), "--frag", frag,
               "--train", w("train.txt", [f"lucid_train_s{a.seed}"]), "--val", w("val.txt", [f"lucid_val_s{a.seed}"]),
               "--cfg", json.dumps(cfg), "--out", tmp, "--threads", str(a.threads), "--score"] + specs
        subprocess.run(cmd, check=True)
        fit = json.load(open(os.path.join(tmp, "fit.json")))
        meta = {"method": "LUCID", "seed": a.seed, "epochs": fit["epochs"], "fit_s": fit["fit_s"], "n_train": fit["n_train"]}
        for r, (u, sids) in T.items():
            s, nfr = np.full(len(u), -np.inf), 0
            for sid in sids:   # unit max per segment, folded (units carry their segment id: the same max; for memory)
                e = _lucid_rows(os.path.join(tmp, f"{r}__{sid}.npz"), sid)
                s = np.maximum(s, _unit_max(u, e[["scenario_id", "src", "win"]], e.score.to_numpy())); nfr += len(e)
                del e
                os.remove(os.path.join(tmp, f"{r}__{sid}.npz"))
            np.savez(os.path.join(a.out, "scores", f"LUCID__s{a.seed}__{r}.npz"), score=s)
            meta[f"fragments_{r}"] = nfr
    json.dump(meta, open(os.path.join(a.out, "scores", f"LUCID__s{a.seed}.json"), "w"))
    print(meta, flush=True)


def _lucid_rows(path, sid):
    """Scored fragments of one segment as (scenario_id, src = the client host, win, score) rows: each fragment
    counts in the 1-s window of its first packet and, when it crosses into the next one, in that window too."""
    z = np.load(path)
    src, dst = z["src"].astype(str), z["dst"].astype(str)
    host = np.where(src == N.SERVER, dst, src); ok = (src == N.SERVER) | (dst == N.SERVER)
    k0, k1 = np.floor(z["first_ts"]).astype(int), np.floor(z["last_ts"]).astype(int)
    d = pd.DataFrame({"scenario_id": sid, "src": host, "k0": k0, "k1": k1, "score": z["score"]})[ok]
    assert (d.k1 - d.k0 <= 1).all()
    two = d[d.k1 > d.k0]
    return pd.concat([d.assign(win=d.k0), two.assign(win=two.k1)], ignore_index=True)


# ------------------------------------------------------------------ stage: report (P1, P2 and the rest)
METHODS = ["CARD", "RF-history", "RF", "LUCID"]


def better(x, ref, lower=True):
    """B.3 rule: x better than ref by more than one seed SD (the larger of the two SDs)."""
    d = (ref.mean() - x.mean()) if lower else (x.mean() - ref.mean())
    return bool(d > max(x.std(ddof=1), ref.std(ddof=1)))


def _rates(s, u, t):
    p = s >= t
    y = u.y.to_numpy()
    rec = p[y == 1].mean(); fpr = p[y == 0].mean()
    return {"recall": rec, "fpr_benign": fpr, "fa_per_benign_host_hour": fpr * 3600, "ba": (rec + 1 - fpr) / 2,
            "coverage": float(np.isfinite(s).mean())}


def cmd_report(a):
    from scipy import stats as ST
    U = _load_units(a)
    uv, ue = U[U.role == "val"].reset_index(drop=True), U[U.role == ("val" if a.smoke else "test")].reset_index(drop=True)
    if a.smoke: U = U.assign(role=U.role.replace({"val": "test"}))
    sc = lambda m, s, r: np.load(os.path.join(a.out, "scores", f"{m}__s{s}__{r}.npz"))["score"]
    rows, per_type = [], []
    for seed in SEEDS:
        rv = N.rates(sc("RF-history", seed, "val"), uv.y.to_numpy(), uv.cls.to_numpy(), np.nextafter(0.5, 1))["recall"]
        for m in a.methods.split(","):
            sv, se = sc(m, seed, "val"), sc(m, seed, "test")
            t1 = N.thr_recall(sv, uv.y.to_numpy(), rv)
            if np.isnan(t1): t1 = np.min(sv[np.isfinite(sv)])
            t2 = N.thr_fpr(sv, uv.y.to_numpy(), 0.01)
            for crit, t in (("P1", t1), ("P2", t2)):
                x = _rates(se, ue, t)
                rows.append({"seed": seed, "method": m, "criterion": crit, "r_target": rv if crit == "P1" else np.nan, "thr": t,
                             "val_recall": float((sv[uv.y == 1] >= t).mean()), "val_fpr": float((sv[uv.y == 0] >= t).mean()), **x})
                for k, g in ue[ue.y == 1].groupby("interval"):
                    per_type.append({"seed": seed, "method": m, "criterion": crit, "attack": k, "units": len(g),
                                     "recall": float((se[g.index] >= t).mean())})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)
    PT = pd.DataFrame(per_type); PT.to_csv(os.path.join(a.out, "recall_per_attack_per_seed.csv"), index=False)
    PT.groupby(["criterion", "method", "attack"]).recall.agg(["mean", "std"]).to_csv(os.path.join(a.out, "recall_per_attack.csv"))
    Sm = R.groupby(["criterion", "method"])[["fpr_benign", "fa_per_benign_host_hour", "recall", "ba", "coverage", "val_recall", "val_fpr"]].agg(["mean", "std"])
    Sm.to_csv(os.path.join(a.out, "summary.csv"))
    g = lambda m, c, col: R[(R.method == m) & (R.criterion == c)].set_index("seed")[col].sort_index()
    c1, r1 = g("CARD", "P1", "fpr_benign"), g("RF-history", "P1", "fpr_benign")
    c2, r2 = g("CARD", "P2", "recall"), g("RF-history", "P2", "recall")
    p1 = better(c1, r1, lower=True)
    p2 = not ((r2.mean() - c2.mean()) > max(c2.std(ddof=1), r2.std(ddof=1)))
    tt = lambda x, y: float(ST.ttest_rel(x, y).pvalue) if np.any(x.to_numpy() != y.to_numpy()) else 1.0
    pv = {"P1": tt(c1, r1), "P2": tt(c2, r2)}
    order = sorted(pv, key=pv.get); holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k])); holm[k] = run
    boot = _bootstrap(a, ue, sc)
    # Verdicts (author 2026-12-13): the rule's outcome, except that a criterion is "not evaluable" when neither CARD
    # nor RF-history flags any validation attack unit at its threshold in any seed (P2 here: 73 validation benign units
    # allow no false alarm at 1%, and a benign unit scores 1.0, so the threshold sits above every score). Label renamed
    # from "uninformative" (2026-12-14); the rule is unchanged.
    dead = lambda c: bool((R[(R.criterion == c) & R.method.isin(["CARD", "RF-history"])].val_recall == 0).all())
    verdict = {c: "not evaluable" if dead(c) else ("pass" if ok else "fail") for c, ok in (("P1", p1), ("P2", p2))}
    res = {"P1": {"verdict": verdict["P1"], "rule_outcome": "pass" if p1 else "fail", "card_fpr_benign": [c1.mean(), c1.std(ddof=1)], "rf_history_fpr_benign": [r1.mean(), r1.std(ddof=1)],
                  "p_paired": pv["P1"], "p_holm": holm["P1"], "bootstrap_diff_ci95": boot["P1"]},
           "P2": {"verdict": verdict["P2"], "rule_outcome": "pass" if p2 else "fail", "card_recall": [c2.mean(), c2.std(ddof=1)], "rf_history_recall": [r2.mean(), r2.std(ddof=1)],
                  "p_paired": pv["P2"], "p_holm": holm["P2"], "bootstrap_diff_ci95": boot["P2"]}}
    res["audit"] = _audit(U)
    json.dump(res, open(os.path.join(a.out, "criteria.json"), "w"), indent=1, default=float)
    print(Sm.round(4).to_string()); print(json.dumps(res, indent=1, default=float))


def _bootstrap(a, ue, sc, reps=2000):
    """Cluster bootstrap over the test day's attack intervals (recall) and benign spans (FPR), seed-mean difference
    CARD - RF-history at each criterion's thresholds (recomputed thresholds are not resampled: validation fixed)."""
    R = pd.read_csv(os.path.join(a.out, "per_seed.csv"))
    thr = {(r.method, r.criterion, r.seed): r.thr for r in R.itertuples()}
    att = [g.index.to_numpy() for _, g in ue[ue.y == 1].groupby("interval")]
    ben = [g.index.to_numpy() for _, g in ue[ue.y == 0].groupby("interval")]
    flag = {}
    for m in ("CARD", "RF-history"):
        for seed in SEEDS:
            se = sc(m, seed, "test")
            for c in ("P1", "P2"): flag[(m, c, seed)] = se >= thr[(m, c, seed)]
    rng = np.random.default_rng(20261211)
    out = {"P1": [], "P2": []}
    for _ in range(reps):
        ia = np.concatenate([att[i] for i in rng.integers(len(att), size=len(att))])
        ib = np.concatenate([ben[i] for i in rng.integers(len(ben), size=len(ben))])
        d1 = np.mean([flag[("CARD", "P1", s)][ib].mean() - flag[("RF-history", "P1", s)][ib].mean() for s in SEEDS])
        d2 = np.mean([flag[("CARD", "P2", s)][ia].mean() - flag[("RF-history", "P2", s)][ia].mean() for s in SEEDS])
        out["P1"].append(d1); out["P2"].append(d2)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def _audit(U):
    """EXP09b-style identifier and time lookups on the units: majority label per value on the training day's train
    and val units, applied to the test units (unseen value -> benign). BA on the test units."""
    tr, te = U[U.role.isin(["train", "val"])], U[U.role == "test"]
    out = {}
    off = {d: v["utc_offset_h"] * 3600 for d, v in DAYS.items()}
    tod = lambda u: ((u.origin + u.win + u.day.map(off)) % 86400 // 60).astype(int)
    for name, f in (("source_address", lambda u: u.src), ("time_of_day_minute", tod)):
        maj = tr.assign(v=f(tr)).groupby("v").y.mean().gt(0.5)
        p = f(te).map(maj).fillna(False).astype(bool).to_numpy(); y = te.y.to_numpy()
        out[name] = {"ba": float((p[y == 1].mean() + 1 - p[y == 0].mean()) / 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", choices=["segments", "flowcount", "split", "extract", "extract_phase", "units", "sample", "fit", "report"])
    ap.add_argument("--phase", choices=["card", "lucid", "elem"], default="")
    ap.add_argument("--data", default="/mnt/jesis/CICDDoS2019"); ap.add_argument("--timeline", default="")
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--method", default=""); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="pipeline check on 01-12 segments only: the val units stand in for the test units")
    ap.add_argument("--methods", default=",".join(METHODS), help="report: the methods scored (P1, P2 and the bootstrap use CARD and RF-history only)")
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--only", default="", help="extract: these segment ids only (smoke test)")
    a = ap.parse_args()
    check_drive(a)
    {"segments": cmd_segments, "flowcount": cmd_flowcount, "split": cmd_split, "extract": cmd_extract, "extract_phase": cmd_extract_phase, "units": cmd_units, "sample": cmd_sample, "fit": cmd_fit,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
