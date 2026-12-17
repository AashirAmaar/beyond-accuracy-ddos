"""Streaming reader for NSB-2P header-only captures (EXP17 adapters; METHOD_PLAN §4b).

The generator (sim/p1b_v2p.cc) writes microsecond pcap files, snaplen 96, compressed with zstd:
  <id>_gateway.pcap.zst  linktype 101 (raw IPv4): every packet the router forwards to or from the server, before the
                         bottleneck queue;
  <id>_server.pcap.zst   linktype 9 (PPP, 2-byte header 0x0021): server side of the bottleneck, after the queue.
Timestamps are simulation seconds (the capture starts at t = 0), the time base of <id>_hybrid_windows.csv.

tshark keeps per-frame state for the whole file (several GB for the heaviest scenarios, 26 M packets), so this module
parses the fixed IPv4/TCP/UDP headers itself, in chunks, with numpy. Its fields are checked against tshark on pilot
captures by check_vs_tshark() (python3 nsb2p_pcap.py --check <capture>).

Every open goes through analysis/sealed_guard.check: sealed captures cannot be read before the final run.
Attack labels come from the scenario's own window file (addresses whose src_role is "attacker"), never from a
hard-coded address list.
"""
import os, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sealed_guard  # noqa: E402

DTYPE = np.dtype([("ts", "f8"), ("src", "u4"), ("dst", "u4"), ("proto", "u1"), ("sport", "u2"), ("dport", "u2"),
                  ("ip_len", "u2"), ("ttl", "u1"), ("ip_flags", "u1"), ("tcp_seq", "u4"), ("tcp_ack", "u4"),
                  ("tcp_hdr", "u1"), ("tcp_flags", "u2"), ("tcp_win", "u2"), ("tcp_len", "i4"), ("udp_len", "u2"),
                  ("icmp_type", "u1"), ("payload_captured", "u1"), ("frag_off", "u2")])
LINK = {101: 0, 228: 0, 9: 2}          # link-layer header bytes before IPv4


def ip_str(a):
    a = int(a)
    return f"{a >> 24}.{(a >> 16) & 255}.{(a >> 8) & 255}.{a & 255}"


def ip_int(s):
    p = [int(x) for x in s.split(".")]
    return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]


def _parse(buf, link):
    """Parse whole records in buf; return (structured array, bytes consumed)."""
    n, o, offs = len(buf), 0, []
    frm = int.from_bytes
    while o + 16 <= n:
        incl = frm(buf[o + 8:o + 12], "little")
        if o + 16 + incl > n:
            break
        offs.append(o)
        o += 16 + incl
    if not offs:
        return np.zeros(0, DTYPE), o
    b = np.frombuffer(buf, np.uint8)
    off = np.asarray(offs, np.int64)
    u32 = lambda p: (b[p].astype(np.uint32) << 24) | (b[p + 1].astype(np.uint32) << 16) | (b[p + 2].astype(np.uint32) << 8) | b[p + 3]
    u16 = lambda p: (b[p].astype(np.uint16) << 8) | b[p + 1]
    le32 = lambda p: b[p].astype(np.uint32) | (b[p + 1].astype(np.uint32) << 8) | (b[p + 2].astype(np.uint32) << 16) | (b[p + 3].astype(np.uint32) << 24)
    caplen = le32(off + 8).astype(np.int64)
    ip = off + 16 + link
    r = np.zeros(len(off), DTYPE)
    r["ts"] = le32(off) + le32(off + 4) / 1e6
    ihl = (b[ip] & 15).astype(np.int64) * 4
    # ip_flags = byte 6 as tshark's ip.flags (3.6) and LUCID read it (flags plus the top bits of the fragment offset)
    r["ip_len"] = u16(ip + 2); r["ip_flags"] = b[ip + 6]; r["ttl"] = b[ip + 8]; r["proto"] = b[ip + 9]
    r["frag_off"] = u16(ip + 6) & 0x1FFF
    r["src"] = u32(ip + 12); r["dst"] = u32(ip + 16)
    l4 = ip + ihl
    cap_end = off + 16 + caplen
    first = r["frag_off"] == 0        # non-first fragments (benign video datagrams above the MTU) have no L4 header
    tcp = first & (r["proto"] == 6) & (l4 + 20 <= cap_end)
    udp = first & (r["proto"] == 17) & (l4 + 8 <= cap_end)
    icmp = first & (r["proto"] == 1) & (l4 + 1 <= cap_end)
    l4c = np.where(tcp | udp, l4, ip)    # safe index for non-TCP/UDP rows (values masked below)
    sport, dport = u16(l4c), u16(l4c + 2)
    r["sport"] = np.where(tcp | udp, sport, 0); r["dport"] = np.where(tcp | udp, dport, 0)
    lt = np.where(tcp, l4, ip)
    doff = ((b[lt + 12] >> 4).astype(np.int64)) * 4
    r["tcp_seq"] = np.where(tcp, u32(lt + 4), 0); r["tcp_ack"] = np.where(tcp, u32(lt + 8), 0)
    r["tcp_hdr"] = np.where(tcp, doff, 0)
    r["tcp_flags"] = np.where(tcp, ((b[lt + 12].astype(np.uint16) & 0x0F) << 8) | b[lt + 13], 0)
    r["tcp_win"] = np.where(tcp, u16(lt + 14), 0)
    r["tcp_len"] = np.where(tcp, r["ip_len"].astype(np.int64) - ihl - doff, 0)
    r["udp_len"] = np.where(udp, u16(np.where(udp, l4 + 4, ip)), 0)
    r["icmp_type"] = np.where(icmp, b[np.where(icmp, l4, ip)], 0)
    hdr_end = np.where(tcp, l4 + doff, np.where(udp, l4 + 8, l4))
    payload = np.where(tcp, r["tcp_len"], np.where(udp, r["udp_len"].astype(np.int64) - 8, ~first * 1))
    r["payload_captured"] = (payload > 0) & (cap_end > hdr_end)
    return r, o


def read(path, chunk_bytes=64 << 20):
    """Yield structured arrays of packets, in capture order, from a .pcap or .pcap.zst file."""
    sealed_guard.check(path)
    # realpath: zstd skips symbolic links ("is a symbolic link, ignoring"); EXP19 input folders hold links
    proc = subprocess.Popen(["zstd", "-dc", os.path.realpath(path)], stdout=subprocess.PIPE) if str(path).endswith(".zst") else None
    f = proc.stdout if proc else open(path, "rb")
    complete = False
    try:
        g = f.read(24)
        assert g[:4] == b"\xd4\xc3\xb2\xa1", f"{path}: not a little-endian microsecond pcap"
        link = LINK[int.from_bytes(g[20:24], "little")]
        rest = b""
        while True:
            data = f.read(chunk_bytes)
            if not data and not rest:
                break
            buf = rest + data
            arr, used = _parse(buf, link)
            rest = buf[used:]
            if len(arr):
                yield arr
            if not data:
                assert not rest, f"{path}: {len(rest)} trailing bytes"
                complete = True
                break
    finally:
        if proc and not complete:          # caller stopped early: stop zstd, no error
            proc.kill()
        f.close()
        if proc and proc.wait() != 0 and complete:
            raise RuntimeError(f"zstd failed on {path}")


def scenario_files(sim_dir, sid, view="gateway"):
    """Capture and window file of one scenario; both pass the sealed guard."""
    cap = os.path.join(sim_dir, f"{sid}_{view}.pcap.zst")
    win = os.path.join(sim_dir, f"{sid}_hybrid_windows.csv")
    return sealed_guard.check(cap), sealed_guard.check(win)


def roles(window_csv):
    """Address -> role (tcp_client, voip, video, attacker, server) from the scenario's own window file."""
    sealed_guard.check(window_csv)
    w = pd.read_csv(window_csv, usecols=["src_ip", "src_role", "attack_start", "attack_stop", "attack_kind"])
    role = {ip_int(a): r for a, r in w.groupby("src_ip").src_role.first().items()}
    return role, float(w.attack_start.iloc[0]), float(w.attack_stop.iloc[0]), str(w.attack_kind.iloc[0])


def l4_present(r):
    return (r["frag_off"] == 0) & np.isin(r["proto"], (1, 6, 17))


def protocols_string(r):
    """frame.protocols for our traffic (link prefix omitted): ip:tcp[:data], ip:udp[:data], ip:data (non-first fragment).
    One deliberate difference from Wireshark 3.6: Wireshark decodes TCP payload on port 5000 (the simulator's server
    port) as GSM over IP (ip.access, "tcp:gsm_ipa:gsm_abis_rsl"), a port heuristic; here it is the generic "data"."""
    l4 = np.where(r["proto"] == 6, "tcp", np.where(r["proto"] == 17, "udp", np.where(r["proto"] == 1, "icmp", "")))
    s = np.where(l4_present(r), np.char.add("ip:", l4.astype("U4")), "ip")
    return np.where(r["payload_captured"].astype(bool), np.char.add(s, ":data"), s)


def check_vs_tshark(path, n=200000):
    """Compare the first n packets field by field with tshark; returns the share of agreeing values per field."""
    fields = ["frame.time_epoch", "ip.src", "ip.dst", "ip.proto", "ip.len", "ip.ttl", "ip.flags", "tcp.srcport",
              "tcp.dstport", "udp.srcport", "udp.dstport", "tcp.seq_raw", "tcp.ack_raw", "tcp.hdr_len", "tcp.flags",
              "tcp.window_size_value", "tcp.len", "udp.length", "frame.protocols"]
    cmd = f"zstd -dc '{path}' | tshark -r - -n -c {n} -T fields -E separator=/t -E occurrence=f " + " ".join(f"-e {x}" for x in fields)
    t = pd.read_csv(subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout,
                    sep="\t", names=fields, header=None, dtype=str, keep_default_na=False)
    r = np.concatenate([a for a in read(path)])[:len(t)]
    num = lambda c: pd.to_numeric(t[c].replace("", "0"), errors="coerce").fillna(0)
    hexn = lambda c: t[c].replace("", "0x0").apply(lambda x: int(x, 16))
    tcp = r["proto"] == 6
    cmp = {
        "ts": np.isclose(num("frame.time_epoch").values, r["ts"], atol=1e-6),
        "ip.src": t["ip.src"].values == np.array([ip_str(x) for x in r["src"]]),
        "ip.dst": t["ip.dst"].values == np.array([ip_str(x) for x in r["dst"]]),
        "ip.proto": num("ip.proto").values == r["proto"], "ip.len": num("ip.len").values == r["ip_len"],
        "ip.ttl": num("ip.ttl").values == r["ttl"], "ip.flags": hexn("ip.flags").values == r["ip_flags"],
        "sport": np.where(tcp, num("tcp.srcport"), num("udp.srcport")) == r["sport"],
        "dport": np.where(tcp, num("tcp.dstport"), num("udp.dstport")) == r["dport"],
        "tcp.seq_raw": num("tcp.seq_raw").values == r["tcp_seq"], "tcp.ack_raw": num("tcp.ack_raw").values == r["tcp_ack"],
        "tcp.hdr_len": num("tcp.hdr_len").values == r["tcp_hdr"], "tcp.flags": hexn("tcp.flags").values == r["tcp_flags"],
        "tcp.window_size_value": num("tcp.window_size_value").values == r["tcp_win"],
        "tcp.len": num("tcp.len").values == r["tcp_len"], "udp.length": num("udp.length").values == r["udp_len"],
        "frame.protocols": t["frame.protocols"].str.replace(r"^(raw|ppp):", "", regex=True)
                           .str.replace("tcp:gsm_ipa:gsm_abis_rsl", "tcp:data").values == protocols_string(r),
    }
    out = {k: float(np.mean(v)) for k, v in cmp.items()}
    bad = {k: t["frame.protocols"].values[~v][:3].tolist() for k, v in cmp.items() if k == "frame.protocols" and (~v).any()}
    return len(t), out, bad


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--check":
        for p in sys.argv[2:]:
            n, agree, bad = check_vs_tshark(p)
            print(os.path.basename(p), n, "packets;", {k: round(v, 6) for k, v in agree.items()}, bad or "")
