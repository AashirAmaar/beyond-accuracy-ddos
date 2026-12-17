#!/usr/bin/env python3
"""EXP17: one Sec-CDAN configuration, fit and scored (official Sec-CDAN, external/sec-cdan 9881168; its environment).

    external/sec-cdan/.venv/bin/python analysis/baselines/seccdan_run.py --bif <dir> --train <ids> --val <ids>
            --score <name>=<ids> [...] --cfg '<json>' --fields PL IAT DIR WIN FLG TTL --out <dir>
            [--adapt <ids>]        # Sec-CDAN adaptation to these scenarios' unlabelled biflows (final run only, D31)

Biflows: seccdan_adapter.py --per-scenario output (<id>.parquet, first 20 packets per biflow). The official code
reads, pads and scales each set (data/reader.get_data_labels: minmax_symlog with config.yaml's parameters, fixed, so
no statistic is fitted on any set), builds its DataModule and approach, and runs its fit (approach.fit: Adam, early
stopping and checkpoint on the **validation** loss, config.yaml patience 10, at most max_epochs) followed by
approach.validate (reloads the best checkpoint). The official train/validation/test split of the reader
(train_val_test_split, row-level) is not used: the sets are the configuration-group splits passed here.
Source-only = approach "baseline" (the source model of Sec-CDAN). With --adapt: approach "sec_cdan", task 1 as
source-only, then its adaptation (_adapt) on the target biflows with their labels replaced by -1; the validation
loader of the adaptation is the **source** validation set (the official trainer would use labelled target
validation data; using it would put target labels into checkpoint selection). Writes <out>/<name>.npz per score
list (quintuple index, scenario, P(attack)) and fit.json.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "external/sec-cdan/src")
sys.path.insert(0, os.path.dirname(HERE))
import sealed_guard  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bif", required=True); ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--score", nargs="*", default=[]); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fields", nargs="+", default=["PL", "IAT", "DIR", "WIN", "FLG", "TTL"]); ap.add_argument("--adapt", default="")
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--adapt-epochs", type=int, default=100, help="config.yaml adapt_epochs (iter_per_epoch 1000 each)")
    a = ap.parse_args()
    import pandas as pd
    os.makedirs(a.out, exist_ok=True); work = os.path.join(a.out, "sets"); os.makedirs(work, exist_ok=True)
    ids = lambda p: [l.strip() for l in open(p) if l.strip()]
    os.chdir(SRC); sys.path.insert(0, SRC)
    from data.dataset_config import dataset_config
    from data.reader import get_data_labels

    def write(name, path):
        df = pd.concat([pd.read_parquet(sealed_guard.check(os.path.join(a.bif, f"{s}.parquet"))) for s in ids(path)])
        p = os.path.join(work, name, "d.parquet"); os.makedirs(os.path.dirname(p), exist_ok=True); df.to_parquet(p)
        dataset_config[f"nsb_{name}"] = {"path": p, "label_column": "LABEL-bin"}
        return df

    sets = {"train": a.train, "val": a.val} | dict(s.split("=", 1) for s in a.score) | ({"adapt": a.adapt} if a.adapt else {})
    frames = {k: write(k, v) for k, v in sets.items()}
    c = json.loads(a.cfg)
    sys.argv = ["main.py", "--approach", "sec_cdan" if a.adapt else "baseline", "--src-dataset", "nsb_train",
                "--lr", str(c["lr"]), "--batch-size", str(c["batch_size"]), "--max-epochs", str(a.max_epochs),
                "--seed", "42", "--n-thr", str(a.threads), "--log-dir", os.path.join(a.out, "logs"), "--fields", *a.fields] + \
               (["--trg-dataset", "nsb_adapt", "--n-tasks", "2", "--adapt-epochs", str(a.adapt_epochs)] if a.adapt else [])
    from util.args_parser import parse_arguments
    from util.seed import seed_everything
    from util.config import config_threads
    from data.data_module import DataModule
    from approach.approach_factory import get_approach
    args = parse_arguments(); seed_everything(42); config_threads(a.threads)
    D = {}
    for k in sets:
        d = get_data_labels(dataset=f"nsb_{k}", num_pkts=args.num_pkts, fields=args.fields, is_flat=args.is_flat, seed=42)
        D[k] = (d["data"], d["labels"], np.array(d["quintuple"]))
    conv = json.load(open(os.path.join(work, "train", "label-bin_conv.json")))
    assert conv == {"0": 0, "1": 1}, conv                   # label encoding = the binary label
    kw = vars(args) | {"num_classes": 2}
    appr = get_approach(args.approach, **kw)
    appr.datamodule = DataModule(train_dataset=D["train"], val_dataset=D["val"], test_dataset=D["val"], **kw)
    t0 = time.time(); appr.fit(); appr.validate(); fit_s = time.time() - t0
    info = {"fit_s": fit_s, "n_train": int(len(D["train"][1])), "n_val": int(len(D["val"][1]))}
    if a.adapt:
        # as the official Trainer._handle_sup_src_unsup_trg: log dir -> trg, a fresh approach (fresh callbacks, so the
        # checkpoint rule selects among adaptation epochs) loaded from task 1's best checkpoint (_reset_approach). EXP19
        # mock attempt 2 reused the task-1 approach: its ModelCheckpoint kept the source best score, so an adapted epoch
        # was kept only if it beat the source model on source validation (seed 42 "all": none did).
        from util.directory_manager import DirectoryManager
        src_dm, ckpt = appr.datamodule, appr.checkpoint_path
        DirectoryManager().change_log_dir(task="trg")
        appr = get_approach(args.approach, **kw); appr.load_checkpoint(ckpt)
        x, _, q = D["adapt"]
        appr.task = "trg"
        appr.datamodule = DataModule(train_dataset=(x, np.full(len(x), -1, np.int64), q), val_dataset=D["val"], test_dataset=D["val"], **kw)
        t0 = time.time(); appr.adapt(train_dataloader=src_dm.get_adapt_data()); appr.validate(); info["adapt_s"] = time.time() - t0
        mc = [cb for cb in appr.callbacks if type(cb).__name__ == "ModelCheckpoint"]
        info["source_ckpt"] = os.path.basename(ckpt or "")
        info["adapt_ckpt"] = "trg/" + os.path.basename(mc[0].ckpt_path) if mc and mc[0].ckpt_path else "none (source state)"
    for k in [s.split("=", 1)[0] for s in a.score]:
        appr.datamodule.set_test_dataset(D[k]); appr.test()
        lg = appr.outputs["logits"]; p = np.exp(lg - lg.max(1, keepdims=True)); p = p[:, 1] / p.sum(1)
        f = frames[k]
        np.savez(os.path.join(a.out, f"{k}.npz"), index=np.array(D[k][2]).astype(str), score=p.astype(np.float32))
        f[["SCENARIO", "T_FIRST", "IAT"]].assign(IAT=f.IAT.map(lambda v: ",".join(map(str, v)))).reset_index().to_parquet(
            os.path.join(a.out, f"{k}_meta.parquet"))
    json.dump(info, open(os.path.join(a.out, "fit.json"), "w"))
    print("fit", info, flush=True)


if __name__ == "__main__":
    main()
