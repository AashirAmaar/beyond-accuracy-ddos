#!/usr/bin/env python3
"""One entry point for every Paper B result ("Beyond Near-Perfect Accuracy").

    python3 run.py [--stages audit,grid,holdout,transfer,shap,figures,tables] [--out results/<dir>] [--dry-run]

Stages (in order; --stages picks a subset, e.g. to resume):
  audit     RQ-A shortcut audit on all 5,270,508 records                       -> audit/
  grid      RQ1/RQ2/RQ4/RQ5 + inference budget: 2 versions x 3 split protocols
            x 5 seeds x S1-S4 x 5 models (600 fits, resumable)                  -> grid/
  holdout   RQ3 held-out factors, low/high extrapolation, operating envelope   -> holdout/
  transfer  hard-UDP extension transfer (S3)                                   -> transfer/
  shap      SHAP feature importance, XGBoost S4                                -> shap/
  figures   data behind the correlation and network-performance figures       -> figures/
  tables    every manuscript table vs the rebuilt values                       -> VALIDATION.md, tables.csv
Revision experiments (only when named in --stages; plans in experiments/):
  flows     EXP01 flow table with direction, from the per-scenario files      -> flows.parquet
  exp01     EXP01 checks G2, G5, G7, G8                                         -> g2_*.csv ... g8_*.csv
  exp01b    EXP01 G1/G3 with sim/p1b_instrumented.cc on three scenarios         -> sim/, g1g3_*.csv
  imbalance EXP03 record/flow/byte imbalance per configuration (uses FLOWS)     -> counts_*, ratios_*, zero_traffic
  feature_profiles EXP05 feature x window position x class x domain    -> profile_by_window, ecdf, distinct_values
  ablation  EXP06 standard vs performance-aware feature sets, config + held-out -> ablation*.csv
  transformer EXP12 causal Transformer vs RF, RF-history, position probe (.venv-dl) -> results.csv, per_window.csv
  uda       EXP11 Sec-CDAN-style UDA (.venv-dl); domain pair from UDA_ARGS="--source .. --target .."  -> uda*.csv
  inference_cost EXP02 predict-only latency, CPU, memory per 1-s window (needs a quiet machine) -> latency.csv, resources.csv
  methods_reruns EXP07 SHAP and transfer as the Methods state; LogReg diagnostic -> shap_methods*, transfer_methods, logreg_variants
  v2_generate EXP08 the v2 grid, 432 scenarios, heaviest first, resumable        -> sim/, runs.csv
  v2p_generate EXP15 NSB-2P with captures; --args "--split dev|sealed --jobs N", resumable -> sim/, runs.csv, SHA256SUMS
  build_v2  EXP08 v2 grid -> data/v2/v2.parquet + checks (uses GEN_V2)       -> build_checks.csv, counts.csv
  v2_pilot  EXP08 pilot of sim/p1b_v2.cc, 8 scenarios, acceptance checks    -> sim/, pilot_runs.csv, pilot_checks.csv
  legit_tcp EXP04 legitimate TCP by direction; false alarms by direction        -> tcp_*.csv, fpr_by_direction*.csv
  tcp_ntcp5 P19 forward-TCP throughput windows 1-2 vs 4-5, N_tcp = 5 only, from EXP04 tcp_by_window.csv -> tcp_ntcp5_windows.csv, ranges.csv
  framework_v2 EXP09a audit, split protocols, S1-S4 + S3w/S4w on all of v2     -> audit.json, grid.csv, friedman.csv
  ablation_v2 EXP06 on v2 (per-window performance features)                    -> ablation*.csv
  transformer_v2 EXP12 on v2 (.venv-dl; --args "--features S4w" for the per-window set) -> results.csv, per_window.csv
  cicddos2019 EXP09b CIC-DDoS2019 streamed from the archives (python -I)       -> convert_log.csv, sample_counts.csv
  cicddos2019_models EXP09b audit, row/grouped/cross-day splits on the CIC sample (python -I) -> audit*.csv, splits*.csv, feature_map.csv
  figures_revision revision figures (C21, C17, A2, T5) from gated runs          -> fig_*.pdf/png/csv
  writing_derivations EXP13 benign-UDP alarms per flow-hour, v2 SYN-flood summary, v2 attack window -> *.csv
  released_ba EXP13b released-data BA: split gaps (F1, BA), lookup rule and flow-position rules  -> *.csv
  queue_check EXP14 run-time check of queue disc and TCP variant (v1, v2 UDP, v2 SYN; NS_LOG)  -> queue_check.csv
  capture_features EXP16 capture-point tables (100-ms bins, 1-s flow windows); --args "--sim .. --ids .. [--view ..]" -> *_bins100/_flow1s/_win1s.parquet
  card_online EXP16 CARD inputs online from 100-ms counters; --args "--bins .. --ids .. --mode packets|bytes [--check]" -> *_card_<mode>_*.parquet
  v2p_dev_checks EXP15 checks of a finished NSB-2P run; --args "--gen <run> --feat <capture_features out>" -> summary.json, audit.csv, labels.csv
  nsb2p_split EXP16 configuration-group splits + unit table; --args "--scenarios .. --feat .." -> splits.csv, units.parquet, counts.csv
  card_audit EXP16 criterion 5 (ii) lookups + probes on CARD's columns; --args "--feat-train .. --feat-eval .. --scenarios-eval .. --seed .. --eval-role val|test" -> lookup_*.csv, probes_*.csv
  card_train EXP16 CARD / count-only: extract | tune | final (--args "<cmd> --method .. --ref .. --tuned ..") -> sub_*.parquet, <method>/trials.csv, selection.json, scores/
  nsb2p_tabular EXP17 RF-history, RF, XGBoost, LightGBM, CatBoost, LogReg: reference | tune | final       -> reference_recall.csv, <model>_<input>/..., scores/
  nsb2p_transformer EXP17 Transformer (.venv-dl): tune | final                                              -> Transformer/..., scores/, train_log_*.csv
  entropy   EXP17 entropy with dynamic threshold (Tsobdjou 2022 reimplementation): tune | final            -> Entropy/..., scores/
  lucid_extract EXP17 LUCID fragments (1 s, 10 packets; raw or --masked) per scenario     -> frag/<id>.npz
  lucid     EXP17 LUCID (official model in its environment): tune | final --frag ..       -> LUCID_<input>/..., scores/
  seccdan_extract EXP17 Sec-CDAN biflows (first 20 packets; raw or --masked) per scenario  -> bif/<id>.parquet
  seccdan   EXP17 Sec-CDAN (official code in its environment): tune | final --bif ..      -> SecCDAN_<input>/..., scores/
  kitsune   EXP17 Kitsune (official, subset of 96 scenarios; several KitNET sizes per extractor pass): tune | final -> Kitsune_<input>/..., elements/, scores/
  nsb2p_criteria EXP16/EXP19 criteria 1-3 and unit tables from the score files                  -> per_seed.csv, summary.csv, criteria.json
  iforest   EXP17 online iForest (Zhang 2023 reimplementation, .venv-dl): extract | tune | final  -> vec/, iForest_<input>/..., scores/
  nsb2p_selection EXP16/EXP17 selection table of all tuned methods (before the rehearsal)   -> selection.csv
  nsb2p_sanity EXP17 sanity check of the masked packet-level baselines (input diff, score diagnostics) -> inputs.csv, score_diag.csv
  card_v2   EXP16b CARD v2 on dev validation (plan EXP16b): extract | audit | tune | final (validation only) -> elem/, lookup_val_42.csv, card_v2/, scores/
  card_v2_phase EXP16c phase-cue checks of CARD v2 on validation (strata, pass rules, verdict) -> strata.csv, verdict.json
  card_v2_online EXP19 C4: CARD v2 per-window cost from per-flow counters + inference, one thread -> timing.csv, summary.json
  exp18     EXP18 CARD and comparators on CIC-DDoS2019 captures (python -I): segments | extract | units | sample | fit | report -> segments.csv, units.parquet, scores/, criteria.json
  exp19_inputs EXP19 input folders (links dev + evaluation files), C4 scenario pick, extraction throughput
  exp19_gate EXP19 completeness gate of the final score files (no metric) -> gate.csv, gate.json
  exp19_report EXP19 report: C1-C5, false alarms per flow-hour, tests, raw vs masked -> criteria_final.json, main_table.csv
  exp19r    EXP19r (D37): check_scores | assemble | diff_report for the Transformer seed-789 re-score -> <cmd>.json, scores/
  card_ablation EXP16 D19 byte ablation (separability, held-out value lookup); --args "--bins .. --sim .. --ids .." -> separability.csv, lookup.csv
--args "..." appends the same extra arguments to every stage command of the run (e.g. --threads 4); recorded in
run_info.json with the command.
A run writes results/<date>_paperB/ (or --out) with run_info.json: git commit, dirty flag, package versions
and every command, so each table traces back to the exact code.
"""
import argparse, datetime as dt, json, os, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
PY = str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").exists() else sys.executable
A = REPO / "analysis"
PYDL = str(REPO / ".venv-dl/bin/python")   # PyTorch stages (environment-dl.txt); the analysis .venv stays pinned
INSTRUMENTED = REPO / "results/2026-11-16_EXP01b_instrumented/g1g3_summary.csv"  # EXP01 part B, reused
GEN_V2 = REPO / "results/2026-11-19_EXP08_v2_generation"   # 2026-11-17 run was interrupted (docs/runs.md)   # the v2 grid run that build_v2 reads
FLOWS = REPO / "results/2026-11-16_EXP01_generator_checks/flows.parquet"   # EXP01 flow table, reused (RUN.md records it)
STAGES = {
    "audit": lambda o: [PY, A / "audit.py", "--out", o / "audit"],
    "grid": lambda o: [PY, A / "grid.py", "--out", o / "grid"],
    "holdout": lambda o: [PY, A / "holdout.py", "--out", o / "holdout"],
    "transfer": lambda o: [PY, A / "transfer.py", "--out", o / "transfer"],
    "shap": lambda o: [PY, A / "shap_s4.py", "--out", o / "shap"],
    "figures": lambda o: [PY, A / "figures.py", "--out", o / "figures"],
    "tables": lambda o: [PY, A / "tables.py", o],
    # revision experiments (experiments/REGISTER.md); not part of the default run
    "flows": lambda o: [PY, A / "flows.py", "--out", o / "flows.parquet"],
    "exp01": lambda o: [PY, A / "exp01_checks.py", "--flows", o / "flows.parquet", "--out", o],
    "exp01b": lambda o: [PY, A / "exp01_instrumented.py", "--out", o],
    "imbalance": lambda o: [PY, A / "imbalance.py", "--flows", FLOWS, "--out", o],
    "feature_profiles": lambda o: [PY, A / "feature_profiles.py", "--flows", FLOWS, "--out", o],
    "ablation": lambda o: [PY, A / "ablation.py", "--flows", FLOWS, "--out", o],
    "transformer": lambda o: [PYDL, A / "transformer.py", "--flows", FLOWS, "--out", o],
    "uda": lambda o: [PYDL, A / "uda.py", *os.environ.get("UDA_ARGS", "").split(), "--out", o],  # pair via UDA_ARGS
    "inference_cost": lambda o: [PY, A / "inference_cost.py", "--transformer",
                                 REPO / "results/2026-11-16_EXP12_transformer_released/model_42.pt", "--out", o],
    "methods_reruns": lambda o: [PY, A / "methods_reruns.py", "--out", o],
    "v2_generate": lambda o: [PY, A / "v2_generate.py", "--out", o],
    "v2p_generate": lambda o: [PY, A / "v2p_generate.py", "--out", o],   # split via --args "--split dev"
    "build_v2": lambda o: [PY, A / "build_v2.py", "--gen", GEN_V2, "--out", o],
    "v2_pilot": lambda o: [PY, A / "v2_pilot.py", "--out", o],
    "legit_tcp": lambda o: [PY, A / "legit_tcp.py", "--flows", FLOWS, "--instrumented", INSTRUMENTED, "--out", o],
    "tcp_ntcp5": lambda o: [PY, A / "tcp_ntcp5_ranges.py", "--out", o],
    "framework_v2": lambda o: [PY, A / "framework_v2.py", "--out", o],
    "ablation_v2": lambda o: [PY, A / "ablation.py", "--versions", "v2", "--out", o],
    "transformer_v2": lambda o: [PYDL, A / "transformer.py", "--version", "v2", "--out", o],
    "cicddos2019": lambda o: [PY, "-I", A / "cicddos2019.py", "--out", o],   # untrusted input: isolated mode
    "cicddos2019_models": lambda o: [PY, "-I", A / "cicddos2019_models.py", "--out", o],   # untrusted input: isolated mode
    "figures_revision": lambda o: [PY, A / "figures_revision.py", "--out", o],
    "writing_derivations": lambda o: [PY, A / "writing_derivations.py", "--out", o],
    "released_ba": lambda o: [PY, A / "released_ba.py", "--out", o],
    "queue_check": lambda o: [PY, A / "queue_check.py", "--out", o],
    "capture_features": lambda o: [PY, A / "capture_features.py", "--out", o],   # inputs via --args
    "card_online": lambda o: [PY, A / "card_online.py", "--out", o],             # inputs and mode via --args
    "card_ablation": lambda o: [PY, A / "card_ablation.py", "--out", o],         # inputs via --args
    "v2p_dev_checks": lambda o: [PY, A / "v2p_dev_checks.py", "--out", o],       # inputs via --args
    "nsb2p_split": lambda o: [PY, A / "nsb2p_split.py", "--out", o],             # inputs via --args
    "card_audit": lambda o: [PY, A / "card_audit.py", "--out", o],               # inputs via --args
    "card_train": lambda o: [PY, A / "card_train.py", "--out", o],               # subcommand + options via --args
    "nsb2p_tabular": lambda o: [PY, A / "nsb2p_tabular.py", "--out", o],         # subcommand + options via --args
    "nsb2p_transformer": lambda o: [PYDL, A / "nsb2p_transformer.py", "--out", o],   # subcommand via --args (.venv-dl)
    "entropy": lambda o: [PY, A / "baselines/entropy_tsobdjou.py", "--out", o],  # subcommand via --args
    "lucid_extract": lambda o: [PY, A / "baselines/lucid_adapter.py", "extract", "--out", o / "frag"],  # --sim --ids [--masked] via --args
    "lucid": lambda o: [PY, A / "baselines/lucid_method.py", "--out", o],        # tune | final via --args
    "seccdan_extract": lambda o: [PY, A / "baselines/seccdan_adapter.py", "--per-scenario", "--out", o / "bif"],  # --sim --ids [--masked] via --args
    "seccdan": lambda o: [PY, A / "baselines/seccdan_method.py", "--out", o],    # tune | final via --args
    "kitsune": lambda o: [PY, A / "baselines/kitsune_method.py", "--out", o],    # tune | final via --args (subset)
    "nsb2p_criteria": lambda o: [PY, A / "nsb2p_criteria.py", "--out", o],       # --scores <runs> --eval-role via --args
    "iforest": lambda o: [PYDL, A / "baselines/iforest_zhang.py", "--out", o],   # extract | tune | final via --args (.venv-dl)
    "nsb2p_selection": lambda o: [PY, A / "nsb2p_selection.py", "--out", o],     # --tuned <runs> via --args
    "nsb2p_sanity": lambda o: [PY, A / "nsb2p_sanity.py", "--out", o],           # --scores <runs> --ids <ids> via --args
    "card_v2": lambda o: [PY, A / "card_v2.py", "--out", o],                     # EXP16b: extract | audit | tune | final via --args
    "card_v2_phase": lambda o: [PY, A / "card_v2_phase.py", "--out", o],         # EXP16c: --scores <runs> --criteria <dir> via --args
    "card_v2_online": lambda o: [PY, A / "card_v2_online.py", "--out", o],       # EXP19 C4 timing via --args
    "exp19_inputs": lambda o: [PY, A / "exp19_inputs.py", "--out", o],           # EXP19 link | c4pick | throughput via --args
    "exp19_gate": lambda o: [PY, A / "exp19_gate.py", "--out", o],               # EXP19 completeness gate via --args
    "exp19_report": lambda o: [PY, A / "exp19_report.py", "--out", o],           # EXP19 report stage via --args
    "exp19r": lambda o: [PY, A / "exp19r.py", "--out", o],                       # EXP19r (D37) subcommand via --args
    "exp18": lambda o: [PY, "-I", A / "exp18_cic.py", "--out", o],                # EXP18 CIC-DDoS2019 subcommand via --args
}
PAPER = ["audit", "grid", "holdout", "transfer", "shap", "figures", "tables"]   # the default: the manuscript's results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(PAPER))
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--args", default="", help="extra arguments appended to every stage command")
    a = ap.parse_args()
    stages = a.stages.split(",")
    assert not set(stages) - set(STAGES), f"unknown stages; choose from {list(STAGES)}"
    out = Path(a.out).resolve() if a.out else REPO / "results" / f"{dt.date.today()}_paperB"
    git = lambda *x: subprocess.run(["git", "-C", REPO, *x], capture_output=True, text=True).stdout.strip()
    pkgs = subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()  # one entry per line (wheel paths hold spaces)
    info = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "started": dt.datetime.now().isoformat(timespec="seconds"), "stages": stages, "packages": pkgs, "commands": []}
    if any(STAGES[s](Path("."))[0] == PYDL for s in stages):
        info["packages_dl"] = subprocess.run([PYDL, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    for stage in [s for s in STAGES if s in stages]:
        cmd = [str(x) for x in STAGES[stage](out)] + shlex.split(a.args)
        print(f"[{stage}] {shlex.join(cmd)}", flush=True)
        if a.dry_run:
            continue
        info["commands"].append({"stage": stage, "cmd": cmd})
        (out / "run_info.json").write_text(json.dumps(info, indent=1))
        if subprocess.run(cmd, cwd=REPO).returncode:
            sys.exit(f"stage {stage} failed; resume with --out {out} --stages {stage},...")
    if not a.dry_run:
        info["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        (out / "run_info.json").write_text(json.dumps(info, indent=1))
        print(f"done: {out}")


if __name__ == "__main__":
    main()
