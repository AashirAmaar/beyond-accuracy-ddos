#!/usr/bin/env python3
"""EXP15: checks of a finished NSB-2P generation run (PROJECT_STATE §5c step 7; the run's RUN.md "Checks").

    python3 analysis/v2p_dev_checks.py --gen <generation run> --feat <capture_features output> --out <dir>

Part 1, integrity (generation run only): every scenario of the run's scenario table finished once (runs.csv),
failed.csv absent or empty, four non-empty files per scenario, SHA256SUMS complete (4 lines per scenario, no path
twice) and verified, generator source and binary unchanged since launch (generator.txt).
Part 2, scenario facts: attack window per scenario (summary files: distinct starts, ranges), queue in the summary
equals the queue in the id, attacker activity at the gateway (first / last attacker packet vs the attack window).
Part 3, labels: FlowMonitor's attack-labelled window records (hybrid_windows.csv: label != normal) whose attacker
sent nothing at the gateway in that window (the NSB-2 label artefact), attackers with no packet at all, and the
activity-aware label counts of the capture-point records (capture_features.py, D17).
Part 4, shortcut audit on the capture-point 1-s flow windows, restricted to the criteria unit (CRITERIA.md A.2:
records toward the server, windows k >= 2; the label part above uses every window); 5 folds grouped by
configuration, i.e. the scenario id without its seed: per feature column, held-out value lookup BA (EXP09a rule:
a value never seen among benign training records of the same protocol -> attack); position probe (window index),
protocol-only, and population features (window table joined to the records) as single-feature depth-3 trees
(class_weight balanced: with 81% attack records an unweighted tree predicts the majority class and shows BA 0.5);
count-only lookup on the low-load part (D23). Mean and SD over folds.
Sealed data are never read: every path goes through sealed_guard.check.
"""
import argparse, glob, hashlib, json, os, subprocess, sys
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "baselines"))
import sealed_guard  # noqa: E402

FILES = ("hybrid_windows.csv", "summary.csv", "gateway.pcap.zst", "server.pcap.zst")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def integrity(gen, verify=True):
    sealed_guard.check(gen)
    tab = pd.read_csv(os.path.join(gen, [f for f in os.listdir(gen) if f.startswith("scenarios_")][0]))
    runs = pd.read_csv(os.path.join(gen, "runs.csv"))
    fail = os.path.join(gen, "failed.csv")
    r = {"scenarios_in_table": len(tab), "runs_rows": len(runs), "runs_unique": runs.scenario_id.nunique(),
         "runs_equal_table": set(runs.scenario_id) == set(tab.scenario_id),
         "failed_rows": len(pd.read_csv(fail)) if os.path.exists(fail) else 0}
    missing = [(s, f) for s in tab.scenario_id for f in FILES
               if not os.path.exists(p := os.path.join(gen, "sim", f"{s}_{f}")) or os.path.getsize(p) == 0]
    r["missing_or_empty_files"] = len(missing)
    lines = [l.split() for l in open(os.path.join(gen, "SHA256SUMS")) if l.strip()]
    paths = [l[1] for l in lines]
    r["sha_lines"] = len(lines); r["sha_paths_unique"] = len(set(paths)); r["sha_expected"] = 4 * len(tab)
    if verify:
        bad = [p for h, p in lines if sha(os.path.join(gen, p)) != h]
        r["sha_mismatch"] = len(bad)
    g = dict(l.split(" ", 1) for l in open(os.path.join(gen, "generator.txt")).read().splitlines() if " " in l)
    r["source_unchanged"] = sha(g["source"]) == g["sha256"].strip()
    r["binary_unchanged"] = sha(g["binary"]) == g["binary_sha256"].strip()
    return r, tab


def scenario_facts(gen, tab):
    rows = []
    for s in tab.scenario_id:
        m = pd.read_csv(sealed_guard.check(os.path.join(gen, "sim", f"{s}_summary.csv")))
        rows.append(m.iloc[0].to_dict())
    m = pd.DataFrame(rows).merge(tab[["scenario_id", "queue", "part", "attackKind", "nAttackers", "seed"]],
                                 on="scenario_id", suffixes=("", "_id"))
    dur = m.attack_stop - m.attack_start
    return m, {"distinct_attack_starts": int(m.attack_start.nunique()), "scenarios": len(m),
               "attack_start_min_max": [float(m.attack_start.min()), float(m.attack_start.max())],
               "attack_duration_min_max": [float(dur.min()), float(dur.max())],
               "queue_summary_equals_id": bool((m["queue"] == m["queue_id"]).all())}


def labels(gen, feat, tab):
    out = []
    for s in tab.scenario_id:
        w = pd.read_csv(sealed_guard.check(os.path.join(gen, "sim", f"{s}_hybrid_windows.csv")),
                        usecols=["src_ip", "src_role", "window_start", "label", "attack_start", "attack_stop"])
        f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{s}_gateway_flow1s.parquet")),
                            columns=["src", "src_role", "win", "pkts", "label"])
        att = f[f.src_role == "attacker"]
        active = set(zip(att.src, att.win))
        fm = w[(w.src_role == "attacker") & (w.label != "normal")]
        fm_keys = set(zip(fm.src_ip, fm.window_start.astype(int)))
        n_att = w[w.src_role == "attacker"].src_ip.nunique()
        both = len(active) and len(fm_keys)
        assert not both or active & fm_keys, f"{s}: no overlap of capture and FlowMonitor keys (key types?)"
        out.append({"scenario_id": s, "fm_attack_records": len(fm),
                    "fm_attack_records_without_traffic": int(sum((a, k) not in active for a, k in zip(fm.src_ip, fm.window_start.astype(int)))),
                    "capture_attack_records": int(f.label.sum()),
                    "capture_attack_records_outside_fm_attack": int(sum(k not in fm_keys for k in active)),
                    "attackers": n_att, "attackers_without_any_packet": n_att - att.src.nunique(),
                    "first_attack_packet_window": int(att.win.min()) if len(att) else -1,
                    "last_attack_packet_window": int(att.win.max()) if len(att) else -1,
                    "attack_start": float(w.attack_start.iloc[0]), "attack_stop": float(w.attack_stop.iloc[0])})
    return pd.DataFrame(out)


def audit(feat, tab, k=5):
    cols_meta = set(pd.read_csv(os.path.join(feat, "columns.csv")).query("group in ['meta','label']").column)
    parts = []
    for s in tab.scenario_id:
        f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{s}_gateway_flow1s.parquet")))
        f = f[(f.dst_role == "server") & (f.win >= 2)]
        p = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{s}_gateway_win1s.parquet")))
        parts.append(f.merge(p.drop(columns=["scenario_id", "view", "orphan_fragments"], errors="ignore"), on="win", how="left"))
    d = pd.concat(parts, ignore_index=True)
    d = d.merge(tab[["scenario_id", "part"]], on="scenario_id")
    d["group"] = d.scenario_id.str.replace(r"_seed\d+$", "", regex=True)
    groups = pd.read_csv(os.path.join(feat, "columns.csv")).set_index("column").group.to_dict()
    feats = [c for c in d.columns if c in groups and c not in cols_meta and d[c].dtype != object]
    y = d.label.values; res = []
    folds = list(GroupKFold(min(k, d.group.nunique())).split(d, y, d.group))

    def lookup(col, mask=None):
        ba = []
        for tr, te in folds:
            if mask is not None: te = te[mask[te]]
            if len(np.unique(y[te])) < 2: continue
            v, pr = np.nan_to_num(d[col].values.astype(float), nan=-1e18), d.proto.values  # NaN = its own value
            pred = np.zeros(len(te), int)
            for proto in np.unique(d.proto.values[te]):
                seen = np.unique(np.round(v[tr][(y[tr] == 0) & (pr[tr] == proto)], 9))
                sel = pr[te] == proto
                pred[sel] = ~np.isin(np.round(v[te][sel], 9), seen)
            ba.append(balanced_accuracy_score(y[te], pred))
        return ba

    def stump(X):
        ba = []
        for tr, te in folds:
            m = DecisionTreeClassifier(max_depth=3, random_state=42, class_weight="balanced").fit(X[tr], y[tr])
            ba.append(balanced_accuracy_score(y[te], m.predict(X[te])))
        return ba

    for c in feats:
        ba = lookup(c)
        res.append({"check": "lookup", "column": c, "group": groups[c], "ba_mean": np.mean(ba), "ba_sd": np.std(ba)})
    low = (d.part == "lowload").values
    for c in ("pkts", "pkts_b0"):
        ba = lookup(c, low)
        res.append({"check": "lookup_lowload", "column": c, "group": groups[c], "ba_mean": np.mean(ba) if ba else np.nan,
                    "ba_sd": np.std(ba) if ba else np.nan})
    for name, X in (("position_probe", d[["win"]].values), ("protocol_only", d[["proto"]].values)):
        ba = stump(X); res.append({"check": name, "column": name, "group": "probe", "ba_mean": np.mean(ba), "ba_sd": np.std(ba)})
    for c in [c for c in feats if groups[c] == "population"]:
        ba = stump(d[[c]].fillna(0).values)
        res.append({"check": "population_stump", "column": c, "group": "population", "ba_mean": np.mean(ba), "ba_sd": np.std(ba)})
    return pd.DataFrame(res), {"records": len(d), "attack_share": float(y.mean()), "configuration_groups": d.group.nunique()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True); ap.add_argument("--feat", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-verify", action="store_true", help="skip re-hashing every output file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    integ, tab = integrity(a.gen, not a.no_verify)
    m, facts = scenario_facts(a.gen, tab)
    m.to_csv(os.path.join(a.out, "scenario_facts.csv"), index=False)
    lab = labels(a.gen, a.feat, tab); lab.to_csv(os.path.join(a.out, "labels.csv"), index=False)
    lab_sum = {"fm_attack_records": int(lab.fm_attack_records.sum()),
               "fm_attack_records_without_traffic": int(lab.fm_attack_records_without_traffic.sum()),
               "capture_attack_records": int(lab.capture_attack_records.sum()),
               "capture_attack_records_outside_fm_attack": int(lab.capture_attack_records_outside_fm_attack.sum()),
               "attackers_without_any_packet": int(lab.attackers_without_any_packet.sum()),
               "scenarios_with_silent_attackers": int((lab.attackers_without_any_packet > 0).sum()),
               "scenarios_first_attack_packet_before_start_window":
                   int(((lab.first_attack_packet_window >= 0) & (lab.first_attack_packet_window < np.floor(lab.attack_start))).sum()),
               "scenarios_last_attack_packet_after_stop_window": int((lab.last_attack_packet_window > np.floor(lab.attack_stop)).sum()),
               "scenarios_without_attack_packet": int((lab.first_attack_packet_window < 0).sum())}
    aud, aud_info = audit(a.feat, tab); aud.to_csv(os.path.join(a.out, "audit.csv"), index=False)
    summary = {"integrity": integ, "scenario_facts": facts, "labels": lab_sum, "audit": aud_info}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))
    print(aud.sort_values("ba_mean", ascending=False).round(3).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
