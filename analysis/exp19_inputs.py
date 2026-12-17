#!/usr/bin/env python3
"""EXP19 §2: one input folder per input type with the dev files and the evaluation scenarios' files (symbolic links;
scenario ids carry the split, and every reader passes the sealed guard on the link's path).

    python3 analysis/exp19_inputs.py link --dev <dir> --eval <dir> --glob '*.npz' --ids <eval ids> --out <dir> [--sub <file>]

Every dev file matching --glob is linked; then every evaluation file of --ids. A name present in both (the mock run:
the evaluation scenarios are dev scenarios) keeps the dev link, and the evaluation copy is compared with it by content
(content_manifest.content_hash) into links_check.csv; a difference fails the step. --sub links a training-subsample
file next to the links (card_v2's sub.parquet). Prints counts.

    python3 analysis/exp19_inputs.py c4pick --feat <features> --ids <candidates> --out <dir>
C4 scenario (plan §3.4): among the candidates, the most distinct (src, proto) toward the server in the gateway 1-s
flow windows; ties -> first id in sorted order. Writes c4.csv, c4_id.txt.

    python3 analysis/exp19_inputs.py throughput --sim <dev sim> --sid <id> --out <dir>
Reported with C4 (not a pass condition): raw-packet extraction throughput (packets/s, one process) of
capture_features, the LUCID, Sec-CDAN and Kitsune adapters (raw) on one dev scenario. Writes throughput.csv.
"""
import argparse, glob, os, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
from content_manifest import content_hash  # noqa: E402
import sealed_guard  # noqa: E402


def c4pick(feat, ids, out):
    rows = []
    for s in ids:
        f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{s}_gateway_flow1s.parquet")), columns=["src", "proto", "dst_role"])
        rows.append((s, int(f[f.dst_role == "server"].groupby(["src", "proto"]).ngroups)))
    C = pd.DataFrame(rows, columns=["scenario_id", "host_pair_flows_toward_server"]).sort_values(
        ["host_pair_flows_toward_server", "scenario_id"], ascending=[False, True])
    C.to_csv(os.path.join(out, "c4.csv"), index=False)
    open(os.path.join(out, "c4_id.txt"), "w").write(C.scenario_id.iloc[0] + "\n")
    print(C.head(5).to_string(index=False), flush=True)


def throughput(sim, sid, out):
    import nsb2p_pcap as P
    import capture_features as CF
    cap, _ = P.scenario_files(sim, sid)
    n = sum(len(x) for x in P.read(cap))
    py = sys.executable; B = os.path.join(HERE, "baselines")
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        idf = os.path.join(tmp, "ids.txt"); open(idf, "w").write(sid + "\n")
        t0 = time.perf_counter(); CF.extract(sim, sid); rows.append(("capture_features", time.perf_counter() - t0))
        for name, cmd in [("LUCID adapter", [py, os.path.join(B, "lucid_adapter.py"), "extract", "--sim", sim, "--ids", idf, "--out", os.path.join(tmp, "l"), "--time-window", "1", "--packets", "10"]),
                          ("Sec-CDAN adapter", [py, os.path.join(B, "seccdan_adapter.py"), "--per-scenario", "--sim", sim, "--ids", idf, "--out", os.path.join(tmp, "s")]),
                          ("Kitsune adapter", [py, os.path.join(B, "kitsune_adapter.py"), "--sim", sim, "--ids", idf, "--out", os.path.join(tmp, "k")])]:
            t0 = time.perf_counter(); subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL); rows.append((name, time.perf_counter() - t0))
    T = pd.DataFrame(rows, columns=["extractor", "seconds"]); T["packets"] = n; T["packets_per_s"] = n / T.seconds; T["scenario"] = sid
    T.to_csv(os.path.join(out, "throughput.csv"), index=False); print(T.to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["link", "c4pick", "throughput"]); ap.add_argument("--dev", default=""); ap.add_argument("--eval", default="")
    ap.add_argument("--glob", default=""); ap.add_argument("--ids", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--sub", default=""); ap.add_argument("--feat", default=""); ap.add_argument("--sim", default=""); ap.add_argument("--sid", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.cmd == "c4pick": return c4pick(a.feat, [l.strip() for l in open(a.ids) if l.strip()], a.out)
    if a.cmd == "throughput": return throughput(a.sim, a.sid, a.out)
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    n_dev = 0
    for f in sorted(glob.glob(os.path.join(a.dev, a.glob))):
        d = os.path.join(a.out, os.path.basename(f))
        if not os.path.lexists(d): os.symlink(os.path.realpath(f), d)
        n_dev += 1
    rows, n_eval = [], 0
    for f in sorted(glob.glob(os.path.join(a.eval, a.glob))):
        b = os.path.basename(f)
        if not any(b.startswith(s + "_") or b.startswith(s + ".") or b.startswith(s + "__") for s in ids): continue
        d = os.path.join(a.out, b)
        if os.path.lexists(d) and os.path.realpath(d) != os.path.realpath(f):
            rows.append({"file": b, "equal": content_hash(os.path.realpath(d)) == content_hash(f)})
        elif not os.path.lexists(d):
            os.symlink(os.path.realpath(f), d)
        n_eval += 1
    if a.sub: os.symlink(os.path.realpath(a.sub), os.path.join(a.out, "..", os.path.basename(a.sub))) if not os.path.lexists(os.path.join(a.out, "..", os.path.basename(a.sub))) else None
    C = pd.DataFrame(rows, columns=["file", "equal"]); C.to_csv(os.path.join(a.out, "..", f"links_check_{os.path.basename(a.out.rstrip('/'))}.csv"), index=False)
    print(f"{n_dev} dev files, {n_eval} evaluation files of {len(ids)} ids; {len(C)} compared, {int((~C.equal).sum()) if len(C) else 0} different", flush=True)
    assert not len(C) or C.equal.all(), "an evaluation copy differs from the dev file of the same scenario"
    assert n_eval >= len(ids), f"evaluation files missing: {n_eval} < {len(ids)}"


if __name__ == "__main__":
    main()
