"""Shared definitions of EXP16/EXP17/EXP19 on NSB-2P (experiments/EXP16_card_baselines_dev.md; frozen criteria
experiments/nsb2p/CRITERIA.md). Used unchanged by the dev runs, the rehearsal and the final run.

  group_key(sid)        configuration group of a scenario id: the id without "nsb2p_<split>_" and "_seed<n>", so dev
                        and sealed ids of one configuration share the key (CRITERIA B.1; 720 groups)
  make_splits(table)    CRITERIA B.2: per split seed, within each stratum part x attack kind x queue (sorted), groups
                        in sorted order permuted by numpy default_rng(seed): round(20%) -> test, of the rest round(20%)
                        -> validation, remainder -> train
  units(feat, sid)      the evaluation units of a scenario (CRITERIA A.2-A.3): (source host -> server, 1-s window k >= 2)
                        with >= 1 datagram at the gateway; y = source is an attacker; class attack / benign_tcp /
                        benign_udp from the source's role (tcp_client; voip, video)
  unit_scores(...)      CRITERIA A.4: a method's unit score = max over its elements in the unit; a unit without an
                        element gets -inf (plan §2.11: never flagged; coverage reported)
  thr_recall, thr_fpr   operating points (plan §2.10; CRITERIA C1, C2): highest threshold with recall >= r; lowest
                        threshold with benign FPR <= f; a unit is flagged when score >= threshold
  rates(...)            recall, FPR per benign class, BA at a threshold
Sealed paths go through sealed_guard.check.
"""
import os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sealed_guard  # noqa: E402
from common import SEEDS  # noqa: E402

SPLITS = os.path.join(REPO, "experiments/nsb2p/splits.csv")
SERVER = "10.2.1.2"
TEST_FRAC = VAL_FRAC = 0.20
CLS = {"attacker": "attack", "tcp_client": "benign_tcp", "voip": "benign_udp", "video": "benign_udp"}


def group_key(sid):
    return re.sub(r"_seed\d+$", "", re.sub(r"^nsb2p_[a-z]+_", "", sid))


def make_splits(table, seeds=SEEDS):
    t = table.assign(group=table.scenario_id.map(group_key))
    g = t.groupby("group").agg(part=("part", "first"), attackKind=("attackKind", "first"), queue=("queue", "first"),
                               n=("scenario_id", "size")).reset_index()
    assert (t.groupby("group")[["part", "attackKind", "queue"]].nunique() == 1).all().all()
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for (part, kind, queue), s in g.sort_values("group").groupby(["part", "attackKind", "queue"], sort=True):
            gs = rng.permutation(s.group.to_numpy())
            nt = int(round(TEST_FRAC * len(gs))); rest = gs[nt:]; nv = int(round(VAL_FRAC * len(rest)))
            for grp, role in [(x, "test") for x in gs[:nt]] + [(x, "val") for x in rest[:nv]] + [(x, "train") for x in rest[nv:]]:
                rows.append((seed, grp, part, kind, queue, role))
    return pd.DataFrame(rows, columns=["seed", "group", "part", "attackKind", "queue", "role"])


def load_splits(path=SPLITS):
    return pd.read_csv(path)


def roles(splits, seed):
    """group -> role (train / val / test) for one split seed."""
    s = splits[splits.seed == seed]
    return dict(zip(s.group, s.role))


def units(feat, sid):
    f = pd.read_parquet(sealed_guard.check(os.path.join(feat, f"{sid}_gateway_flow1s.parquet")),
                        columns=["src", "src_role", "dst_role", "win", "label"])
    f = f[(f.dst_role == "server") & (f.win >= 2)]
    u = f.groupby(["src", "win"], sort=True).agg(y=("label", "max"), role=("src_role", "first"),
                                                 n_roles=("src_role", "nunique")).reset_index()
    assert (u.n_roles == 1).all() and u.role.isin(list(CLS)).all(), sid
    u["cls"] = u.role.map(CLS)
    assert ((u.cls == "attack") == (u.y == 1)).all(), sid
    u.insert(0, "scenario_id", sid)
    return u.drop(columns=["n_roles", "role"])


def unit_scores(u, elems, col="score"):
    """u: unit table (scenario_id, src, win, ...); elems: (scenario_id, src, win, <col>) per element of a method.
    Returns the unit scores in u's row order (max per unit; -inf without an element)."""
    m = elems.groupby(["scenario_id", "src", "win"], sort=False)[col].max()
    idx = pd.MultiIndex.from_frame(u[["scenario_id", "src", "win"]])
    return m.reindex(idx).fillna(-np.inf).to_numpy()


def thr_recall(score, y, r):
    """Highest threshold t with recall(score >= t) >= r (attack scores only). nan if not reachable."""
    a = np.sort(score[y == 1])[::-1]
    k = int(np.ceil(r * len(a) - 1e-12))
    if k == 0: return np.inf
    t = a[k - 1]
    return t if np.isfinite(t) else np.nan


def thr_fpr(score, y, f):
    """Lowest threshold t with benign FPR(score >= t) <= f."""
    b = np.sort(score[y == 0])[::-1]
    k = int(np.floor(f * len(b) + 1e-12))
    if k >= len(b): return -np.inf
    return np.nextafter(b[k], np.inf)


def rates(score, y, cls, t):
    p = score >= t
    out = {"recall": p[y == 1].mean() if (y == 1).any() else np.nan}
    for c in ("benign_tcp", "benign_udp"):
        m = cls == c
        out[f"fpr_{c[7:]}"] = p[m].mean() if m.any() else np.nan
    out["fpr_benign"] = p[y == 0].mean() if (y == 0).any() else np.nan
    out["ba"] = (out["recall"] + 1 - out["fpr_benign"]) / 2
    return out
