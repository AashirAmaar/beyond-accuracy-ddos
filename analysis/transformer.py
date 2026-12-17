#!/usr/bin/env python3
"""EXP12: lightweight causal Transformer over flow window sequences vs Random Forest
(experiments/EXP12_EXP11_transformer_da.md). Run with .venv-dl/bin/python (PyTorch).

    .venv-dl/bin/python analysis/transformer.py --out results/<run> [--version original] [--seeds 42,...] [--epochs 30]
    .venv-dl/bin/python analysis/transformer.py --version v2 [--features S4w] --out results/<run>
v2: all 432 scenarios (framework_v2.load_v2, as EXP09a; benign classes from src_role, so no --flows); --features S4w
uses the per-window set (b_tx, b_rx, theta, lost packets, loss_win, delay_win, jitter_win) for every model here;
--features S4wnb the per-window set without byte counts (lost packets, loss_win, delay_win, jitter_win; EXP09a §7c).

Per seed (configuration split of the 20% scenario sample, common.split):
  Transformer   1 encoder layer, 2 heads, d_model 64, feed-forward 256, dropout 0.1, learned positions, causal +
                padding masks, one prediction per window from the windows seen so far; class-weighted CE; Adam 1e-3;
                batch 256 flows; early stopping (patience 3) on a validation split of the training configurations
  RF            common.make_model("RF") on S4, per record (the paper's model)
  RF-history    RF on S4 at t, t-1, t-2 of the same flow (absent = 0, plus presence flags)
  probe         RF on (position in flow, window_start) only: what a model can get from where a record sits in time
All are scored on the same test records: common.metrics, FPR per benign class (EXP01 flows), common.per_window;
the Transformer and RF-history also per flow (prediction at the flow's last window).
results.csv, per_window.csv, train_log.csv, model_<seed>.pt
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import S4, SEEDS, deterministic, load_sample, make_model, metrics, per_window, split
import seq_data

KEYS = ["scenario_id", "flow_id"]


class CausalTransformer(nn.Module):
    def __init__(self, n_features, L, d_model=64, heads=2, ff=256, layers=1, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, L, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 2)
        self.register_buffer("causal", torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1))

    def features(self, x, mask):
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        L = x.shape[1]
        return self.encoder(h, mask=self.causal[:L, :L], src_key_padding_mask=~mask)

    def forward(self, x, mask):
        return self.head(self.features(x, mask))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def batches(idx, bs, rng=None):
    idx = rng.permutation(idx) if rng is not None else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def tensors(seq, b, mu, sd):
    x = torch.from_numpy((seq["X"][b] - mu) / sd)
    m = torch.from_numpy(seq["mask"][b])
    x[~m] = 0.0
    return x, m, torch.from_numpy(seq["y"][b])


def train(seq, tr, va, mu, sd, seed, epochs, log, bs=256, lr=1e-3, patience=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalTransformer(len(seq["features"]), seq["L"])
    yv = seq["y"][tr][seq["mask"][tr]]
    w = torch.tensor([len(yv) / (2 * max((yv == 0).sum(), 1)), len(yv) / (2 * max((yv == 1).sum(), 1))], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = math.inf, None, 0
    for ep in range(epochs):
        t0 = time.time(); model.train(); tot = 0.0; nb = 0
        for b in batches(tr, bs, rng):
            x, m, y = tensors(seq, b, mu, sd)
            logits = model(x, m)
            loss = loss_fn(logits[m], y[m])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        vl = evaluate_loss(model, seq, va, mu, sd, loss_fn)
        log.append({"seed": seed, "epoch": ep, "train_loss": tot / nb, "val_loss": vl, "epoch_s": time.time() - t0})
        print(f"  seed {seed} epoch {ep} train {tot / nb:.4f} val {vl:.4f} {time.time() - t0:.1f}s", flush=True)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_loss(model, seq, idx, mu, sd, loss_fn):
    model.eval(); tot = 0.0; n = 0
    for b in batches(idx, 2048):
        x, m, y = tensors(seq, b, mu, sd)
        tot += loss_fn(model(x, m)[m], y[m]).item() * m.sum().item(); n += m.sum().item()
    return tot / n


@torch.no_grad()
def predict(model, seq, idx, mu, sd):
    """Per-record predictions (row index -> 0/1) for the flows idx."""
    model.eval(); rows, preds = [], []
    for b in batches(idx, 2048):
        x, m, _ = tensors(seq, b, mu, sd)
        p = model(x, m).argmax(-1).numpy()
        mm = m.numpy()
        rows.append(seq["rec"][b][mm]); preds.append(p[mm])
    return np.concatenate(rows), np.concatenate(preds)


def history_features(df, k=2, feats=S4):
    """feats (default S4) at t, t-1, ..., t-k of the same flow (absent = 0) plus presence flags."""
    d = df[KEYS + ["window_start"] + feats].copy()
    out = [d[feats].to_numpy()]
    for lag in range(1, k + 1):
        prev = d[KEYS + ["window_start"] + feats].copy()
        prev["window_start"] = prev["window_start"] + lag
        m = d[KEYS + ["window_start"]].merge(prev, on=KEYS + ["window_start"], how="left")
        out.append(m[feats].fillna(0).to_numpy()); out.append(m[feats[0]].notna().to_numpy()[:, None].astype(float))
    return np.hstack(out)


def score(name, test, pred, cls, rows):
    r = {"model": name} | metrics(test, pred)
    for c in ("benign_tcp_fwd", "benign_tcp_rev", "benign_udp"):
        r[f"fpr_{c}"] = float(pred[cls == c].mean()) if (cls == c).any() else np.nan
    rows.append(r)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--version", default="original")
    ap.add_argument("--flows", default=""); ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--features", default="S4", choices=["S4", "S4w", "S4wnb"])
    ap.add_argument("--labels", default="original", choices=["original", "active"],
                    help="v2 only: activity-aware labels; inactive attacker windows are dropped from each sequence")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    if a.version == "v2":
        import framework_v2
        df = framework_v2.load_v2(a.labels)
        feats = {"S4": S4, "S4w": framework_v2.S4W, "S4wnb": framework_v2.EXTRA_SETTINGS["S4wnb"]}[a.features]
    else:
        assert a.labels == "original", "--labels active is defined for v2 only"
        assert a.flows and a.features == "S4", "released versions: --flows needed, S4 only"
        df = load_sample(a.version)
        df = df.merge(pd.read_parquet(a.flows, columns=KEYS + ["cls"]), on=KEYS, how="left", validate="many_to_one")
        feats = S4
    assert df.cls.notna().all()
    seq = seq_data.build(df, feats)
    assert (seq["rec"][:, 0] >= 0).all(), "every flow sequence starts at its first kept window"
    print(f"{a.version}: {len(df):,} records, {len(seq['flow_y']):,} flows, L = {seq['L']}", flush=True)
    Xhist = history_features(df, feats=feats)
    Xprobe = np.c_[(df["window_start"] - df.groupby(KEYS, observed=True)["window_start"].transform("min")).to_numpy(),
                   df["window_start"].to_numpy()]
    rows, wins, log = [], [], []
    for seed in map(int, a.seeds.split(",")):
        tr_rows, te_rows = split(df, "config", seed)
        test = df.iloc[te_rows]
        cls = test.cls.to_numpy()
        ftr, fte = seq_data.flow_split(seq, tr_rows)
        ftr, fva = seq_data.val_split(seq, ftr, seed=seed)
        mu, sd = seq_data.scaler(seq, ftr)
        t0 = time.time()
        model = train(seq, ftr, fva, mu, sd, seed, a.epochs, log)
        fit_s = time.time() - t0
        torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "features": seq["features"], "L": seq["L"]},
                   os.path.join(a.out, f"model_{seed}.pt"))
        r_idx, p = predict(model, seq, fte, mu, sd)
        pred = pd.Series(p, index=r_idx).reindex(te_rows).to_numpy()
        assert not np.isnan(pred).any()
        preds = {"Transformer": pred.astype(int)}
        for name, X in (("RF", df[feats].to_numpy()), ("RF-history", Xhist), ("probe", Xprobe)):
            m = deterministic(make_model("RF").fit(X[tr_rows], df["y"].to_numpy()[tr_rows]))
            preds[name] = np.asarray(m.predict(X[te_rows])).astype(int)
        for name, pr in preds.items():
            r = score(name, test, pr, cls, rows)
            r |= {"seed": seed, "version": a.version, "features": a.features, "labels": a.labels, "unit": "record", "n_params": n_params(model) if name == "Transformer" else np.nan,
                  "fit_s": fit_s if name == "Transformer" else np.nan}
            w = per_window(test, pr); w["model"] = name; w["seed"] = seed; wins.append(w)
            print(f"seed {seed} {name}: F1 {r['f1']:.4f} BA {r['ba']:.4f} FPR fwd {r['fpr_benign_tcp_fwd']:.4f}", flush=True)
        # per flow: the prediction at the flow's last window (Transformer, RF-history)
        mk = seq["mask"][fte]   # last kept position (sequences can have gaps when inactive windows are dropped)
        last = seq["rec"][fte, mk.shape[1] - 1 - np.argmax(mk[:, ::-1], axis=1)]
        pos_in_test = pd.Series(np.arange(len(te_rows)), index=te_rows)
        lt = pos_in_test.loc[last].to_numpy()
        for name in ("Transformer", "RF-history"):
            yy = seq["flow_y"][fte]; pp = preds[name][lt]
            tp = ((pp == 1) & (yy == 1)).sum(); fp = ((pp == 1) & (yy == 0)).sum(); fn = ((pp == 0) & (yy == 1)).sum()
            rows.append({"model": name, "seed": seed, "version": a.version, "features": a.features, "labels": a.labels, "unit": "flow", "n_test": len(yy),
                         "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / max((yy == 0).sum(), 1)})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "results.csv"), index=False)
        pd.concat(wins).to_csv(os.path.join(a.out, "per_window.csv"), index=False)
        pd.DataFrame(log).to_csv(os.path.join(a.out, "train_log.csv"), index=False)
    r = pd.DataFrame(rows)
    s = r.groupby(["version", "unit", "model"])[["f1", "ba", "fpr", "fpr_benign_tcp_fwd", "fpr_benign_udp"]].agg(["mean", "std"])
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
