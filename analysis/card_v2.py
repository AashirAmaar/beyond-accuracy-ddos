#!/usr/bin/env python3
"""EXP16b: CARD v2, one improvement round on dev validation (plan experiments/EXP16b_card_v2.md; author request
2026-12-01, made after the dev rehearsal was seen; decisions on validation only; never scored on dev test here).

    python3 analysis/card_v2.py extract --out <dir> [--jobs 4]                     # element tables + subsample
    python3 analysis/card_v2.py audit   --elem <extract dir> --out <dir>           # C5 (i)/(ii) on seed 42, val
    python3 analysis/card_v2.py tune    --elem <dir> --audit <dir> --ref <RF-history tune dir> --out <dir>
    python3 analysis/card_v2.py final   --elem <dir> --audit <dir> --tuned <dir> --out <dir> [--groups RF+HS] [--calib none] [--name ..]

Element = RF-history's element: the host's directional 5-tuple flow toward the server in 1-s window k >= 2 (unit
score = max over the host's flow-windows of k). Input groups (all label-free, causal at the end of window k):
  RF    RF-history's inputs unchanged (nsb2p_tabular.xcols("RF-history", "nolen"); values from nsb2p_tabular._scenario)
  HS    per source host over windows k-2..k, from the gateway flow windows (TCP flags only, no length): SYNs sent,
        SYN-ACKs returned (rev_syn), their ratio, attempts (5-tuples with a SYN), completed attempts (a pure ACK or a
        data segment in the same 5-tuple within the span), completion share, half-open attempts and share
        (ratios -1 when undefined)
  RESP  CARD's beta, gamma, C of the host-pair flow (src, protocol) at its last active 100-ms bin in window k
        (card_rows.rows, packets mode, flat 1)
  COH   CARD's cohort channels c7, c8, c9 at that bin and its 19 stage-1 window columns of that bin
Learner: HistGradientBoosting (CARD's learner and space), random_state 42, on a per-scenario subsample of at most
1,000 flow-windows per class (default_rng([42, crc32(id)])). Calibration "protocol" (plan 2.2): out-of-fold scores
(3 folds by configuration group) of the training rows give each protocol's benign-score ECDF F_p; element score =
F_p(s) + 1e-6 s. Columns that fail the audit (lookup BA > 0.90 outside the frozen volume group) are dropped.
"""
import argparse, json, os, sys, zlib
import numpy as np
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_rows as CR  # noqa: E402
import card_train as CT  # noqa: E402
import nsb2p_common as N  # noqa: E402
import nsb2p_eval as E  # noqa: E402
import nsb2p_tabular as T  # noqa: E402
import sealed_guard  # noqa: E402
from card_audit import CRITERIA_VOLUME, _vals  # noqa: E402

FEAT = E.DEV_FEAT
NOLEN, _ = T.columns(FEAT)
RF_COLS = T.xcols("RF-history", "nolen", FEAT)
HS_COLS = ["hs_syn", "hs_synack", "hs_synack_ratio", "hs_attempts", "hs_completed", "hs_completion", "hs_halfopen", "hs_halfopen_share"]
RESP_COLS = ["beta", "gamma", "C"]
WIN_COLS = ["w_" + c for c in ["load_mean", "load_max", "load_change", "rtt_mean", "rtt_change", "retx_frac", "active_flows",
                               "new_flows_2s", "departed_flows_2s"] +
            [n + s for n in ("change_dispersion", "share_sped_up", "top_share", "gini", "load_from_risers_when_rtt_up") for s in ("", "_2s")]]
COH_COLS = ["seq_c7_t19", "seq_c8_t19", "seq_c9_t19"] + WIN_COLS
GROUPS = {"RF": RF_COLS, "HS": HS_COLS, "RESP": RESP_COLS, "COH": COH_COLS}
# Supplementary ablation (2026-12-01, after the tune): HS without the SYN-ACK columns. The simulated server never
# answers attack SYNs, so SYN-ACK counts are 0 for every attacker by construction; a real server answers until its
# backlog is full. Completion / half-open (no ACK after the SYN) do not depend on that choice.
GROUPS["HSc"] = [c for c in HS_COLS if c not in ("hs_synack", "hs_synack_ratio")]
ALL = RF_COLS + HS_COLS + RESP_COLS + COH_COLS
# EXP16c phase-cue checks (plan experiments/EXP16c_card_v2_phase.md, author request 2026-12-01). COHnp: COH without the
# three population counts of D28/D33; COHc: COH without all 19 window columns (each the same for every unit of a
# window), i.e. the per-flow cohort channels only; PH: oracle attack-phase indicator (1 if window k overlaps
# [attack_start, attack_stop), capture_features' in_attack_window rule), a control, never a CARD input.
POP = ["w_active_flows", "w_new_flows_2s", "w_departed_flows_2s"]
PHASE = "phase_attack"
GROUPS["COHnp"] = [c for c in COH_COLS if c not in POP]
GROUPS["COHc"] = [c for c in COH_COLS if c not in WIN_COLS]
GROUPS["PH"] = [PHASE]
# EXP16c addendum (plan §5): RESP without C (CARD's bin-level congestion value, shared by every flow of the bin)
GROUPS["RESPnc"] = [c for c in RESP_COLS if c != "C"]
PER_CLASS, METHOD_NO, SPAN = 1000, 103, 3


# ------------------------------------------------------------------ attack phase (EXP16c)
def phase_table(feat, ids):
    """scenario_id -> attack_start, attack_stop (s), from the gateway flow-window table (one value per scenario)."""
    rows = []
    for sid in ids:
        t = pq.read_table(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet")), columns=["attack_start", "attack_stop"])
        a0, a1 = np.unique(t.column(0).to_numpy()), np.unique(t.column(1).to_numpy())
        assert len(a0) == 1 and len(a1) == 1, sid
        rows.append((sid, float(a0[0]), float(a1[0])))
    return pd.DataFrame(rows, columns=["scenario_id", "attack_start", "attack_stop"]).set_index("scenario_id")


def phase_of(start, stop, win):
    """0 pre (k+1 <= start), 1 during ((k+1 > start) and (k < stop), capture_features' in_attack_window), 2 post."""
    w = np.asarray(win, float)
    return np.where(w + 1 <= start, 0, np.where(w < stop, 1, 2))


# ------------------------------------------------------------------ extraction
def _hs(f):
    """Host-level handshake features per (src, k) over windows k-2..k from the host -> server flow windows f."""
    t = f[f.proto == 6][["src", "a", "b", "win", "syn", "rev_syn", "ack_only", "data_pkts"]]
    if not len(t): return pd.DataFrame(columns=["src", "win"] + HS_COLS)
    rep = pd.concat([t.assign(kk=t.win + d) for d in range(SPAN)], ignore_index=True)
    rep["comp"] = rep.ack_only + rep.data_pkts
    g = rep.groupby(["src", "a", "b", "kk"], sort=False)[["syn", "rev_syn", "comp"]].sum().reset_index()
    g["att"] = (g.syn > 0).astype(np.int64); g["done"] = ((g.syn > 0) & (g.comp > 0)).astype(np.int64)
    h = g.groupby(["src", "kk"])[["syn", "rev_syn", "att", "done"]].sum().reset_index().rename(columns={"kk": "win"})
    out = pd.DataFrame({"src": h.src, "win": h.win, "hs_syn": h.syn, "hs_synack": h.rev_syn,
                        "hs_synack_ratio": np.where(h.syn > 0, h.rev_syn / h.syn.clip(lower=1), -1.0),
                        "hs_attempts": h.att, "hs_completed": h.done,
                        "hs_completion": np.where(h.att > 0, h.done / h.att.clip(lower=1), -1.0),
                        "hs_halfopen": h.att - h.done,
                        "hs_halfopen_share": np.where(h.att > 0, (h.att - h.done) / h.att.clip(lower=1), -1.0)})
    return out


def elements(feat, sid):
    """All elements of one scenario: keys (src, proto, win, y, cls) + ALL columns (float32), RF-history's row order."""
    X, src, win, lab = T._scenario(feat, sid, NOLEN, RF_COLS)
    f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet")),
                        columns=["src", "src_role", "dst_role", "a", "b", "proto", "win", "syn", "rev_syn", "ack_only", "data_pkts"])
    f = f[f.dst_role == "server"].reset_index(drop=True)
    k = f[f.win >= 2].reset_index(drop=True)
    assert len(k) == len(X) and (k.src.to_numpy() == src).all() and (k.win.to_numpy() == win).all()
    e = pd.DataFrame(X, columns=RF_COLS)
    e.insert(0, "src", k.src.to_numpy()); e.insert(1, "proto", k.proto.to_numpy().astype(np.int16))
    e.insert(2, "win", k.win.to_numpy().astype(np.int16)); e.insert(3, "y", (k.src_role == "attacker").to_numpy().astype(np.int8))
    e.insert(4, "cls", k.src_role.map(N.CLS).to_numpy())
    assert (e.y.to_numpy() == lab).all()
    hs = _hs(f)
    e = e.merge(hs, on=["src", "win"], how="left")
    r = CR.rows(feat, sid, "packets")
    last = r.sort_values("bin", kind="stable").groupby(["src", "proto", "win"], sort=False).tail(1)
    last = last[["src", "proto", "win"] + RESP_COLS + COH_COLS].astype({"proto": np.int16, "win": np.int16})
    e = e.merge(last, on=["src", "proto", "win"], how="left")
    e[HS_COLS] = e[HS_COLS].fillna({c: (-1.0 if c in ("hs_synack_ratio", "hs_completion", "hs_halfopen_share") else 0.0) for c in HS_COLS})
    e[ALL] = e[ALL].astype(np.float32)
    e = e.copy(); e.insert(0, "scenario_id", sid)
    return e


def _extract_one(out, sid, feat=FEAT, sub=True):
    e = elements(feat, sid)
    e.to_parquet(os.path.join(out, "elem", f"{sid}.parquet"), index=False)
    if not sub: return None, len(e), int(e[RESP_COLS[0]].isna().sum())
    rng = np.random.default_rng([42, zlib.crc32(sid.encode())])
    sub = pd.concat([g.iloc[np.sort(rng.choice(len(g), min(PER_CLASS, len(g)), replace=False))] for _, g in e.groupby("cls", sort=True)],
                    ignore_index=True)
    return sub, len(e), int(e[RESP_COLS[0]].isna().sum())


def extract_eval(out, jobs, feat, ids):
    """EXP19: element tables of evaluation scenarios (sealed; mock: dev), no training subsample."""
    os.makedirs(os.path.join(out, "elem"), exist_ok=True)
    stats = []
    for i in range(0, len(ids), 64):
        res = Parallel(jobs)(delayed(_extract_one)(out, s, feat, False) for s in ids[i:i + 64])
        stats += [(s, n, m) for s, (_, n, m) in zip(ids[i:i + 64], res)]
        print(f"extract: {min(i + 64, len(ids))}/{len(ids)}", flush=True)
    E.free_workers()
    S = pd.DataFrame(stats, columns=["scenario_id", "elements", "elements_without_card_row"]); S.to_csv(os.path.join(out, "elements.csv"), index=False)
    print(f"{S.elements.sum()} elements, {S.elements_without_card_row.sum()} without a CARD row", flush=True)


def extract(out, jobs):
    os.makedirs(os.path.join(out, "elem"), exist_ok=True)
    ids = sorted(E.load_units().scenario_id.unique())
    w, stats = None, []
    for i in range(0, len(ids), 64):
        res = Parallel(jobs)(delayed(_extract_one)(out, s) for s in ids[i:i + 64])
        t = pa.Table.from_pandas(pd.concat([a for a, _, _ in res], ignore_index=True), preserve_index=False)
        w = w or pq.ParquetWriter(os.path.join(out, "sub.parquet"), t.schema)
        w.write_table(t); stats += [(s, n, m) for s, (_, n, m) in zip(ids[i:i + 64], res)]
        print(f"extract: {min(i + 64, len(ids))}/{len(ids)}", flush=True)
    w.close(); E.free_workers()
    S = pd.DataFrame(stats, columns=["scenario_id", "elements", "elements_without_card_row"]); S.to_csv(os.path.join(out, "elements.csv"), index=False)
    print(f"{S.elements.sum()} elements, {S.elements_without_card_row.sum()} without a CARD row", flush=True)


# ------------------------------------------------------------------ audit (C5 (i), (ii)) on seed 42, validation
def _seen(path, cols):
    e = pd.read_parquet(path, columns=["proto", "y"] + cols); b = e[e.y == 0]
    return {(p, c): np.unique(_vals(b.loc[b.proto == p, c].to_numpy())) for p in b.proto.unique() for c in cols}


def audit(elem, out, seed=42, jobs=6):
    os.makedirs(out, exist_ok=True)
    # C5 (i): every RF column is a count / timing / tcp / rtt column of capture_features (or its lag, or a presence
    # flag); HS, RESP, COH are the names above (CARD's own columns: card_online.py). No length, fragment, address,
    # port or time / window-index field.
    g = pd.read_csv(os.path.join(FEAT, "columns.csv")).set_index("column").group
    base = lambda c: c[:-3] if c.endswith(("_l1", "_l2")) else c
    bad = [c for c in RF_COLS if not (c.startswith("present_l") or g.get(base(c)) in ("count", "timing", "tcp", "rtt"))]
    assert not bad, bad
    open(os.path.join(out, "columns_c5i.txt"), "w").write("".join(f"{c}\t{g.get(base(c), 'v2')}\n" for c in ALL))
    role = N.roles(N.load_splits(), seed)
    ids = sorted(E.load_units().scenario_id.unique())
    tr = [s for s in ids if role[N.group_key(s)] == "train"]; ev = [s for s in ids if role[N.group_key(s)] == "val"]
    seen = {}
    for i in range(0, len(tr), 64):
        for s in Parallel(jobs)(delayed(_seen)(os.path.join(elem, "elem", f"{x}.parquet"), ALL) for x in tr[i:i + 64]):
            for k, v in s.items(): seen[k] = np.union1d(seen[k], v) if k in seen else v
    cm = {c: np.zeros(4, np.int64) for c in ALL}
    for s in ev:
        e = pd.read_parquet(os.path.join(elem, "elem", f"{s}.parquet"), columns=["proto", "y"] + ALL)
        y = e.y.to_numpy(); pr = e.proto.to_numpy()
        for c in ALL:
            v = _vals(e[c].to_numpy()); p = np.ones(len(e), bool)
            for q in np.unique(pr):
                m = pr == q
                if (q, c) in seen: p[m] = ~np.isin(v[m], seen[(q, c)])
            cm[c] += np.array([(p & (y == 1)).sum(), (~p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 0)).sum()])
    vol = set(CRITERIA_VOLUME)
    grp = {c: g for g, cs in GROUPS.items() for c in cs}
    rows = []
    for c, (tp, fn, fp, tn) in cm.items():
        tpr, tnr = tp / max(tp + fn, 1), tn / max(fp + tn, 1)
        rows.append({"column": c, "input_group": grp[c], "volume_group": c in vol, "ba": (tpr + tnr) / 2, "tpr": tpr, "tnr": tnr,
                     "n": int(tp + fn + fp + tn)})
    L = pd.DataFrame(rows); L["dropped"] = (~L.volume_group) & (L.ba > 0.90)
    L.to_csv(os.path.join(out, f"lookup_val_{seed}.csv"), index=False)
    open(os.path.join(out, "dropped.txt"), "w").write("".join(c + "\n" for c in L[L.dropped].column))
    print(f"seed {seed}: {len(tr)} training, {len(ev)} validation scenarios; {len(ALL)} columns; dropped {int(L.dropped.sum())}")
    print(L.sort_values("ba", ascending=False).head(30).round(4).to_string(index=False))


def audit_eval(elem, out, seed, eval_units, eval_role="test", jobs=6, sub_dir=None):
    """EXP19 §3.3, CRITERIA C5 (ii) (amendment 3) for one split seed: held-out value lookup of every CARD v2 column
    (training = benign flow-windows of the seed's dev training groups, same protocol) on the flow-windows of the
    evaluation units (eval_units' scenarios whose group has eval_role), BA on all and on the low-load evaluation
    flow-windows (D23); probes protocol-only and position (window index): depth-3 trees, class_weight balanced (D26),
    fit on the training subsample (sub.parquet rows of the training groups). Writes lookup_<role>_<seed>.csv,
    probes_<role>_<seed>.csv."""
    from sklearn.tree import DecisionTreeClassifier
    os.makedirs(out, exist_ok=True)
    role = N.roles(N.load_splits(), seed)
    tr = [s for s in sorted(E.load_units().scenario_id.unique()) if role[N.group_key(s)] == "train"]
    ue = E.role_units(E.load_units(eval_units), seed, eval_role); ev = sorted(ue.scenario_id.unique())
    seen = {}
    for i in range(0, len(tr), 64):
        for s in Parallel(jobs)(delayed(_seen)(os.path.join(elem, "elem", f"{x}.parquet"), ALL) for x in tr[i:i + 64]):
            for k, v in s.items(): seen[k] = np.union1d(seen[k], v) if k in seen else v
    E.free_workers()
    sb = pq.read_table(os.path.join(sub_dir or elem, "sub.parquet"), columns=["scenario_id", "proto", "win", "y"]).to_pandas()
    sb = sb[sb.scenario_id.astype(str).map(N.group_key).map(role) == "train"]
    probes = {"protocol_only": ["proto"], "position_window_index": ["win"]}
    trees = {n: DecisionTreeClassifier(max_depth=3, random_state=42, class_weight="balanced").fit(sb[c].to_numpy(), sb.y) for n, c in probes.items()}
    cm = {(c, w): np.zeros(4, np.int64) for c in ALL for w in ("all", "lowload")}
    pm = {n: np.zeros(4, np.int64) for n in probes}
    cnt = lambda y, p: np.array([(p & (y == 1)).sum(), (~p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 0)).sum()])
    for s in ev:
        e = pd.read_parquet(os.path.join(elem, "elem", f"{s}.parquet"), columns=["proto", "win", "y"] + ALL)
        y = e.y.to_numpy(); pr = e.proto.to_numpy(); low = "_lowload_" in s
        for c in ALL:
            v = _vals(e[c].to_numpy()); p = np.ones(len(e), bool)
            for q in np.unique(pr):
                m = pr == q
                if (q, c) in seen: p[m] = ~np.isin(v[m], seen[(q, c)])
            k = cnt(y, p); cm[(c, "all")] += k
            if low: cm[(c, "lowload")] += k
        for n, c in probes.items(): pm[n] += cnt(y, trees[n].predict(e[c].to_numpy()).astype(bool))
    vol, grp = set(CRITERIA_VOLUME), {c: g for g, cs in GROUPS.items() for c in cs if g in ("RF", "HS", "RESP", "COH")}
    ba = lambda k: ((k[0] / max(k[0] + k[1], 1)) + (k[3] / max(k[2] + k[3], 1))) / 2
    L = pd.DataFrame([{"seed": seed, "column": c, "input_group": grp[c], "volume_group": c in vol, "ba": ba(cm[(c, "all")]),
                       "n": int(cm[(c, "all")].sum()), "ba_lowload": ba(cm[(c, "lowload")]), "n_lowload": int(cm[(c, "lowload")].sum())} for c in ALL])
    L["over_090_nonvolume"] = (~L.volume_group) & (L.ba > 0.90)
    L.to_csv(os.path.join(out, f"lookup_{eval_role}_{seed}.csv"), index=False)
    P = pd.DataFrame([{"seed": seed, "probe": n, "ba": ba(pm[n]), "n": int(pm[n].sum())} for n in probes])
    P.to_csv(os.path.join(out, f"probes_{eval_role}_{seed}.csv"), index=False)
    print(f"seed {seed}: {len(tr)} training, {len(ev)} evaluation scenarios ({eval_role}); non-volume columns over 0.90: "
          f"{int(L.over_090_nonvolume.sum())}", flush=True)


# ------------------------------------------------------------------ the method
class V2:
    def __init__(self, elem, audit_dir, units, groups="RF+HS+RESP+COH"):
        self.elem, self.units = elem, units
        self.drop = set(open(os.path.join(audit_dir, "dropped.txt")).read().split())
        self.default = {"hgb": {}, "calib": "protocol", "groups": groups}
        self.space = lambda r: {"hgb": CT.HGB(r), "calib": ["protocol", "none"][int(r.integers(2))], "groups": groups}
        self._sub, self._ph = None, None

    def with_phase(self, d, cols):
        """d with the oracle PH column (EXP16c control) when cols ask for it."""
        if PHASE not in cols: return d
        if self._ph is None: self._ph = phase_table(FEAT, sorted(self.units.scenario_id.unique()))
        sid = d.scenario_id.astype(str)
        ph = phase_of(sid.map(self._ph.attack_start).to_numpy(float), sid.map(self._ph.attack_stop).to_numpy(float), d.win.to_numpy())
        return d.assign(**{PHASE: (ph == 1).astype(np.float32)})

    def cols(self, cfg):
        return [c for g in cfg["groups"].split("+") for c in GROUPS[g] if c not in self.drop]

    def sub(self):
        if self._sub is None:
            self._sub = pq.read_table(os.path.join(self.elem, "sub.parquet"), read_dictionary=["scenario_id", "src", "cls"]).to_pandas()
            self._sub["g"] = self._sub.scenario_id.map(N.group_key)
        return self._sub

    def fit(self, cfg, seed, train_part):
        role = N.roles(N.load_splits(), seed)
        s = self.sub()
        tr = (s.g.map(role) == "train").to_numpy()
        if train_part == "main": tr &= s.scenario_id.str.contains("_main_").to_numpy()
        d = s[tr]; cols = self.cols(cfg); d = self.with_phase(d, cols)
        X, y = d[cols].to_numpy(np.float32), d.y.to_numpy()
        b = {"cols": cols, "m": CT.hgb(cfg["hgb"]).fit(X, y), "calib": cfg["calib"]}
        if cfg["calib"] == "protocol":
            gs = np.array(sorted(d.g.unique())); fold = pd.Series(np.arange(len(gs)) % 3, index=gs)
            f = d.g.map(fold).to_numpy(); oof = np.empty(len(d))
            for k in range(3):
                m = CT.hgb(cfg["hgb"]).fit(X[f != k], y[f != k]); oof[f == k] = m.predict_proba(X[f == k])[:, 1]
            pr = d.proto.to_numpy()
            b["ecdf"] = {int(p): np.sort(oof[(y == 0) & (pr == p)]) for p in np.unique(pr)}
        return b

    def apply(self, b, e):
        s = b["m"].predict_proba(e[b["cols"]].to_numpy(np.float32))[:, 1]
        if b["calib"] == "protocol":
            out = np.full(len(s), np.nan); pr = e.proto.to_numpy()
            for p in np.unique(pr):
                m = pr == p; ref = b["ecdf"].get(int(p))
                out[m] = (np.searchsorted(ref, s[m], side="right") / len(ref) if ref is not None and len(ref) else s[m]) + 1e-6 * s[m]
            s = out
        return s

    def run(self, cfg, seed, train_part, targets):
        b = self.fit(cfg, seed, train_part)
        res = {}
        for name, (_, u) in targets.items():
            keys, sc = [], []
            for sid in sorted(u.scenario_id.unique()):
                e = pd.read_parquet(os.path.join(self.elem, "elem", f"{sid}.parquet"),
                                    columns=["scenario_id", "src", "win", "proto"] + [c for c in b["cols"] if c != PHASE])
                e = self.with_phase(e, b["cols"])
                keys.append(e[["scenario_id", "src", "win"]]); sc.append(self.apply(b, e))
            res[name] = E.unit_max(u, pd.concat(keys, ignore_index=True), np.concatenate(sc))
        return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "extract_eval", "audit", "audit_eval", "tune", "final"]); ap.add_argument("--out", required=True)
    ap.add_argument("--feat", default=FEAT, help="extract_eval: capture_features folder"); ap.add_argument("--ids", default="")
    ap.add_argument("--sub", default="", help="audit_eval: folder with sub.parquet (EXP16b extract)")
    ap.add_argument("--elem", default=""); ap.add_argument("--audit", default=""); ap.add_argument("--ref", default="")
    ap.add_argument("--tuned", default=""); ap.add_argument("--groups", default="RF+HS+RESP+COH"); ap.add_argument("--calib", default="")
    ap.add_argument("--name", default="card_v2"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    E.add_eval_args(ap)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.cmd == "extract": return extract(a.out, a.jobs)
    if a.cmd == "audit": return audit(a.elem, a.out)
    if a.cmd == "extract_eval": return extract_eval(a.out, a.jobs, a.feat, [l.strip() for l in open(a.ids) if l.strip()])
    if a.cmd == "audit_eval":
        for s in E.eval_seeds(a): audit_eval(a.elem, a.out, s, a.eval_units, a.eval_role, sub_dir=a.sub)
        return
    units = E.load_units()
    M = V2(a.elem, a.audit, units)
    if a.cmd == "tune":
        E.tune(M, "card_v2", METHOD_NO, os.path.join(a.out, "card_v2"), units, ref_root=a.ref)
        return
    cfg = json.load(open(os.path.join(a.tuned, "card_v2", "selection.json")))["config"]
    cfg = dict(cfg, groups=a.groups, **({"calib": a.calib} if a.calib else {}))
    print(f"[{a.name}] config {cfg}; columns {len(M.cols(cfg))}", flush=True)
    json.dump(cfg | {"columns": M.cols(cfg)}, open(os.path.join(a.out, f"{a.name}_config.json"), "w"), indent=1)
    if a.eval_units and a.eval_role != "val":   # v2 is never scored on dev test (EXP16b §0): test role only on sealed
        assert E.load_units(a.eval_units).scenario_id.str.startswith("nsb2p_sealed_").all(), "v2: never dev test (EXP16b §0)"
    tf = E.eval_targets(a, units) if a.eval_units else (lambda seed, tp: {"val": (FEAT, E.role_units(units, seed, "val"))})
    E.final(M, a.name, cfg, a.out, tf, seeds=E.eval_seeds(a))   # without --eval-units: validation only (EXP16b plan §0)


if __name__ == "__main__":
    main()
