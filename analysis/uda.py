#!/usr/bin/env python3
"""EXP11: Sec-CDAN-style unsupervised domain adaptation with the EXP12 causal Transformer as backbone
(experiments/EXP12_EXP11_transformer_da.md §2.4; DiMonda2026 §III). Run with .venv-dl/bin/python.

    .venv-dl/bin/python analysis/uda.py --source original --target "v2:attack_kind==udp" --out results/<run>

Domains are a dataset version with an optional filter ("name" or "name:<pandas query>"); released versions
use the 20% scenario sample, v2 all 432 scenarios.
For each seed: the target is split by configuration (common.split): its training part is used WITHOUT labels for
adaptation, its test part for evaluation. The source is split by configuration too: its test part measures
retention after adaptation, and 10% of its training configurations are held out for early stopping.
Features: S4 (released definitions, present in every version); sequences padded to the longer L.
Methods
  source_only   T_src: supervised on the source (as EXP12); evaluated on the target
  dann          T_trg from source_only: L = CE_src - lambda * L_adv, discriminator on features
  cdan          as dann, discriminator on the multilinear map features x softmax(prediction) (CDAN), = Sec-CDAN-style
  target_sup    supervised on the labeled target training part (upper bound)
  fewshot_k     source_only fine-tuned on k labeled target flows (k = 10, 100, 1000; half benign if possible)
Adversarial training: gradient reversal with warm-start coefficient lambda * (2 / (1 + exp(-10 p)) - 1), p = progress;
lambda = 2; discriminator 2 linear layers, hidden 50 (exemplar); batch 128 source + 128 target flows; 150
iterations per epoch; target F1 recorded after every epoch (how quickly it adapts).
uda.csv (final metrics per method and seed: target test, source test = retention, adapt_s), uda_epochs.csv
--labels active (author, 2026-11-20): activity-aware labels on BOTH domains (framework_v2.activity_aware: attacker
records with tx_bytes_window <= 0 dropped; inactive windows leave the flow sequences); drop counts in drops.csv.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import S4, SEEDS, load_sample, metrics, split
import seq_data
from transformer import CausalTransformer, batches, predict, tensors, train


DROPS = []


def load_domain(spec, labels="original"):
    """'name' or 'name:<pandas query>'. Released versions: the 20% scenario sample; v2: all 432 scenarios (EXP09a plan
    §2), so EXP11's v2 domains are the same data as EXP09a and EXP12 on v2. The query is applied after add_keys."""
    name, _, query = spec.partition(":")
    df = load_sample(name, frac=1.0) if name == "v2" else load_sample(name)
    if query:
        df = df.query(query).reset_index(drop=True)
    if labels != "original":
        import framework_v2
        n0, a0 = len(df), int((df.attack_flag == 1).sum())
        df = framework_v2.activity_aware(df, labels, spec)
        DROPS.append({"domain": spec, "records": n0, "attacker_records": a0, "dropped": n0 - len(df), "kept": len(df)})
    return df


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coeff * g, None


class Discriminator(nn.Module):
    def __init__(self, d_in, hidden=50):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h):
        return self.net(h).squeeze(-1)


def target_metrics(model, seq, idx, mu, sd, frame, rows):
    r_idx, p = predict(model, seq, idx, mu, sd)
    pred = pd.Series(p, index=r_idx).reindex(rows).to_numpy().astype(int)
    return metrics(frame.iloc[rows], pred)


def adapt(model, src, s_idx, tgt, t_idx, mu, sd, conditional, seed, epochs, lam, eval_fn, log, tag,
          iters=150, bs=128, lr=1e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_model = model.head.in_features
    disc = Discriminator(d_model * 2 if conditional else d_model)
    opt = torch.optim.Adam(list(model.parameters()) + list(disc.parameters()), lr=lr)
    ys = src["y"][s_idx][src["mask"][s_idx]]
    w = torch.tensor([len(ys) / (2 * max((ys == 0).sum(), 1)), len(ys) / (2 * max((ys == 1).sum(), 1))], dtype=torch.float32)
    ce, bce = nn.CrossEntropyLoss(weight=w), nn.BCEWithLogitsLoss()
    t0 = time.time(); total = epochs * iters; step = 0
    for ep in range(epochs):
        model.train(); disc.train()
        for _ in range(iters):
            p = step / total; step += 1
            coeff = lam * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
            xs, ms, ysb = tensors(src, rng.choice(s_idx, bs), mu, sd)
            xt, mt, _ = tensors(tgt, rng.choice(t_idx, bs), mu, sd)
            hs, ht = model.features(xs, ms), model.features(xt, mt)
            ls = model.head(hs)
            loss_ce = ce(ls[ms], ysb[ms])
            fs, ft = hs[ms], ht[mt]
            if conditional:
                ps = torch.softmax(ls[ms], -1).detach(); pt = torch.softmax(model.head(ht)[mt], -1).detach()
                fs = torch.bmm(ps.unsqueeze(2), fs.unsqueeze(1)).flatten(1)
                ft = torch.bmm(pt.unsqueeze(2), ft.unsqueeze(1)).flatten(1)
            dom = disc(GRL.apply(torch.cat([fs, ft]), coeff))
            lab = torch.cat([torch.ones(len(fs)), torch.zeros(len(ft))])
            loss = loss_ce + bce(dom, lab)
            opt.zero_grad(); loss.backward(); opt.step()
        m = eval_fn(model)
        log.append({"method": tag, "seed": seed, "epoch": ep, "target_f1": m["f1"], "target_ba": m["ba"],
                    "elapsed_s": time.time() - t0})
        print(f"  {tag} seed {seed} epoch {ep}: target F1 {m['f1']:.4f} BA {m['ba']:.4f}", flush=True)
    return model, time.time() - t0


def finetune(model, seq, idx, mu, sd, seed, epochs=20, lr=1e-4, bs=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    yv = seq["y"][idx][seq["mask"][idx]]
    w = torch.tensor([len(yv) / (2 * max((yv == 0).sum(), 1)), len(yv) / (2 * max((yv == 1).sum(), 1))], dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=w); opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for b in batches(idx, bs, rng):
            x, m, y = tensors(seq, b, mu, sd)
            loss = ce(model(x, m)[m], y[m]); opt.zero_grad(); loss.backward(); opt.step()
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True); ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--epochs-src", type=int, default=30); ap.add_argument("--epochs-adapt", type=int, default=15)
    ap.add_argument("--lam", type=float, default=2.0); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--methods", default="source_only,dann,cdan,target_sup,fewshot")
    ap.add_argument("--labels", default="original", choices=["original", "active"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    sdf, tdf = load_domain(a.source, a.labels), load_domain(a.target, a.labels)
    if DROPS:
        pd.DataFrame(DROPS).to_csv(os.path.join(a.out, "drops.csv"), index=False)
    L = None
    src = seq_data.build(sdf, S4); tgt = seq_data.build(tdf, S4)
    assert (src["rec"][:, 0] >= 0).all() and (tgt["rec"][:, 0] >= 0).all()
    if src["L"] != tgt["L"]:
        L = max(src["L"], tgt["L"]); src = seq_data.build(sdf, S4, L); tgt = seq_data.build(tdf, S4, L)
    print(f"source {a.source}: {len(src['flow_y']):,} flows; target {a.target}: {len(tgt['flow_y']):,} flows; L {src['L']}", flush=True)
    methods = a.methods.split(",")
    rows, log = [], []
    pair = f"{a.source} -> {a.target}" + (f" [{a.labels} labels]" if a.labels != "original" else "")
    for seed in map(int, a.seeds.split(",")):
        ttr_rows, tte_rows = split(tdf, "config", seed)
        t_tr, t_te = seq_data.flow_split(tgt, ttr_rows)
        str_rows, ste_rows = split(sdf, "config", seed)          # source test = retention after adaptation
        s_trall, s_te = seq_data.flow_split(src, str_rows)
        s_tr, s_va = seq_data.val_split(src, s_trall, seed=seed)
        mu, sd = seq_data.scaler(src, s_tr)
        evt = lambda m: target_metrics(m, tgt, t_te, mu, sd, tdf, tte_rows)
        evs = lambda m: target_metrics(m, src, s_te, mu, sd, sdf, ste_rows)
        t0 = time.time()
        base = train(src, s_tr, s_va, mu, sd, seed, a.epochs_src, [])
        src_s = time.time() - t0
        state = {k: v.clone() for k, v in base.state_dict().items()}

        def fresh():
            m = CausalTransformer(len(S4), src["L"]); m.load_state_dict(state); return m

        def record(method, model, adapt_s, extra=None):
            tm, sm = evt(model), evs(model)
            rows.append({"pair": pair, "seed": seed, "method": method, "target_f1": tm["f1"], "target_ba": tm["ba"],
                         "target_fpr": tm["fpr"], "target_recall": tm["recall"], "source_f1": sm["f1"],
                         "adapt_s": adapt_s, "source_train_s": src_s} | (extra or {}))
            print(f"seed {seed} {method}: target F1 {tm['f1']:.4f} BA {tm['ba']:.4f} source F1 {sm['f1']:.4f}", flush=True)
        if "source_only" in methods:
            record("source_only", fresh(), 0.0)
        for name, cond in (("dann", False), ("cdan", True)):
            if name in methods:
                m, s = adapt(fresh(), src, s_tr, tgt, t_tr, mu, sd, cond, seed, a.epochs_adapt, a.lam, evt, log, name)
                record(name, m, s)
        if "target_sup" in methods:
            tmu, tsd = seq_data.scaler(tgt, t_tr)
            tr2, va2 = seq_data.val_split(tgt, t_tr, seed=seed)
            t1 = time.time(); m = train(tgt, tr2, va2, tmu, tsd, seed, a.epochs_src, [])
            tm = target_metrics(m, tgt, t_te, tmu, tsd, tdf, tte_rows)
            rows.append({"pair": pair, "seed": seed, "method": "target_sup", "target_f1": tm["f1"], "target_ba": tm["ba"],
                         "target_fpr": tm["fpr"], "target_recall": tm["recall"], "adapt_s": time.time() - t1})
            print(f"seed {seed} target_sup: target F1 {tm['f1']:.4f}", flush=True)
        if "fewshot" in methods:
            rng = np.random.default_rng(seed)
            ben, att = t_tr[tgt["flow_y"][t_tr] == 0], t_tr[tgt["flow_y"][t_tr] == 1]
            for k in (10, 100, 1000):
                kb = min(k // 2, len(ben)); pick = np.r_[rng.choice(ben, kb, replace=False), rng.choice(att, k - kb, replace=False)]
                t1 = time.time(); m = finetune(fresh(), tgt, pick, mu, sd, seed)
                record(f"fewshot_{k}", m, time.time() - t1, {"k": k})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "uda.csv"), index=False)
        pd.DataFrame(log).assign(pair=pair).to_csv(os.path.join(a.out, "uda_epochs.csv"), index=False)
    r = pd.DataFrame(rows)
    print(r.groupby("method")[["target_f1", "target_ba", "source_f1", "adapt_s"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
