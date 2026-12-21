# Beyond Accuracy: code for the controlled evaluation framework and CARD

Code for the paper *Beyond Accuracy: A Controlled Evaluation Framework Exposing Shortcut Learning and Generalization
Limits in ML-Based DDoS Detection* (A. Amaar, X. Li, A. Irshad, F. Rustam; under review). It contains:

- the ns-3 programs that generate the three simulated versions of NS3-DDoSBench (`sim/`),
- the evaluation framework: shortcut audit (RQ-A), split protocols (RQ1), shortcut replacement (RQ2), held-out factors
  and operating envelope (RQ3), metric masking (RQ4), temporal behavior, flow history and inference cost (RQ5) and
  domain adaptation (RQ6) (`analysis/`),
- CARD, the Congestion-Aware Response Detector, its comparators and the evaluation on the sealed test set and on the
  CIC-DDoS2019 packet captures (`analysis/card_*.py`, `analysis/nsb2p_*.py`, `analysis/exp18_cic.py`,
  `analysis/exp19_*.py`, `analysis/baselines/`),
- the success criteria of CARD in every committed version (`preregistration/`, `experiments/nsb2p/`).

## Data

| Data | Where | Used for |
|---|---|---|
| NS3-DDoSBench (released version) and its hard-UDP extension | https://github.com/AashirAmaar/NS3-DDoSBench | RQ-A to RQ6 |
| NS3-DDoSBench v2 | Zenodo, DOI [10.5281/zenodo.25371754](https://doi.org/10.5281/zenodo.25371754) | RQ-A, RQ1, RQ2, RQ4–RQ6 |
| NS3-DDoSBench v3 (packet captures; development and sealed parts) | Zenodo, DOI [10.5281/zenodo.25371754](https://doi.org/10.5281/zenodo.25371754) | CARD |
| Per-scenario outputs of the released version (with addresses and ports) | regenerated with NS3-DDoSBench's `generator/run_benchmark.py` | generator checks (`flows`, `exp01`, `exp01b`) |
| CIC-DDoS2019 flow records and packet captures | Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/ddos-2019.html | RQ-A, RQ1, CARD |

Both v2 and v3 are in one Zenodo record, "NS3-DDoSBench v2 and v3: Simulated DDoS Flow Records and Gateway Packet Captures with Recorded Generating Factors" (https://doi.org/10.5281/zenodo.25371754).
The v3 sealed part was used once, as this paper's sealed test of CARD.

The **v2 and v3 generators and grid files are in this repository**: `sim/p1b_v2.cc` and `analysis/v2_generate.py`
(v2 grid; the v2 scenario table is `experiments/v2/scenarios.csv`, as on Zenodo), `sim/p1b_v2p.cc` and
`analysis/v2p_generate.py` (v3; scenario lists `experiments/nsb2p/scenarios_dev.csv` and `scenarios_sealed.csv`).
The released-version generator is in NS3-DDoSBench.

Expected layout (not in git): `data/released/` (the released CSV files), `data/hard_udp_extension/`,
`data/v2/v2.parquet` (+ `scenarios.csv`), the v3 simulation folders under `results/` with the folder names in
`REPRODUCE.md` (`2026-11-25_EXP15_nsb2p_dev`, `2026-11-26_EXP15_nsb2p_sealed`), the per-scenario outputs of the released version under
`data/per_scenario/performance_medium_overnight_benchmark/` and `.../performance_highbot_overnight_benchmark/` (or the
folder in `NSB_PER_SCENARIO`), and the CIC-DDoS2019 files under a folder passed with `--data`.

## Setup

1. **ns-3.47** with the programs of `sim/` copied to `scratch/` (`p1b_v2.cc` for v2, `p1b_v2p.cc` for v3,
   `p1b_instrumented.cc` for the generator checks). Only needed to regenerate data; the stages find ns-3 at
   `siblings/ns-3.47` (a link to the ns-3 tree). `queue_check` also reads the released generator from
   `siblings/dataset-public` (a clone of NS3-DDoSBench).
2. **Python 3.10.** Analysis environment: `python3 -m venv .venv && .venv/bin/pip install -r environment.txt`.
   PyTorch stages (Transformer, domain adaptation, online isolation forest):
   `python3 -m venv .venv-dl && .venv-dl/bin/pip install -r environment-dl.txt`.
3. **Comparators from prior work**, cloned at the evaluated commits into `external/`, each with the environment listed
   in `analysis/baselines/env_*.txt`:
   LUCID `https://github.com/doriguzzi/lucid-ddos` at `960ef78` (Apache-2.0),
   Sec-CDAN `https://github.com/dav-dm/sec-cdan` at `9881168` (MIT),
   Kitsune `https://github.com/ymirsky/Kitsune-py` at `7c8ea51` (MIT).
   Their code is not included here; `analysis/baselines/` holds our input adapters and runners.
   The entropy detector and the online isolation forest are our reimplementations from
   `experiments/nsb2p/SPEC_entropy_iforest.md`.
4. CIC-DDoS2019 packet captures need `tshark` for LUCID's packet parser.

## Running

Every result is produced by one entry point, which records the commit, the package versions and every command in
`run_info.json` of the run folder:

```bash
python3 run.py --stages <stage[,stage...]> --out results/<run folder> [--args "<extra arguments>"]
python3 run.py --help        # all stages
```

`REPRODUCE.md` lists every run behind the paper with its stages and the exact command, in the order the runs were made.
Later stages read earlier runs by folder name, so keep the names. Long jobs were run through
`analysis/lanes/job.sh` (systemd user units with a memory cap); this is optional.

Main entry points by part of the paper:

| Paper | Stages |
|---|---|
| Shortcut audit, Table II | `audit`, `released_ba`, `framework_v2`, `cicddos2019`, `cicddos2019_models` |
| RQ1 split protocols | `grid`, `released_ba`, `framework_v2`, `cicddos2019_models` |
| RQ2 shortcut replacement | `ablation`, `ablation_v2`, `transfer`, `shap`, `methods_reruns`, `legit_tcp`, `tcp_ntcp5` |
| RQ3 held-out factors, operating envelope | `holdout`, `tables` |
| RQ4 metric masking, false alarms per flow-hour | `grid`, `tables`, `writing_derivations`, `framework_v2` |
| RQ5 per-window recall, flow history, inference cost | `grid`, `transformer`, `transformer_v2`, `inference_cost` |
| RQ6 domain adaptation | `uda` |
| v2 and v3 generation | `v2_generate`, `build_v2`, `v2p_generate`, `v2p_dev_checks`, `capture_features` |
| CARD design, tuning, comparators (development data) | `nsb2p_split`, `card_audit`, `card_train`, `card_v2`, `card_v2_phase`, `nsb2p_tabular`, `nsb2p_transformer`, `entropy`, `iforest`, `lucid_extract`, `lucid`, `seccdan_extract`, `seccdan`, `kitsune`, `nsb2p_selection` |
| CARD sealed test (C1–C5) | `exp19_inputs`, the final fits of the stages above, `card_v2_online`, `exp19_gate`, `exp19_report`, `exp19r` |
| CARD on CIC-DDoS2019 packet captures | `exp18` |
| Figures | `figures_revision` (TikZ sources in `figures/tikz/`) |

The sealed scenarios of v3 are read only with the SHA-256 of `experiments/nsb2p/CRITERIA.md` as key
(`analysis/sealed_guard.py`); the file must stay byte-identical.

## License

- **Code:** MIT License (`LICENSE`). The ns-3 programs in `sim/` are built against ns-3, which is licensed under GPL-2.0.
- **Data:** the data files in this repository (`experiments/v2/`, the scenario lists, splits and id lists in
  `experiments/nsb2p/`) and the NS3-DDoSBench v2 and v3 records on Zenodo are licensed under Creative Commons
  Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA`.

## Citation

Please cite the paper (reference to be added on publication) and the dataset record on Zenodo,
"NS3-DDoSBench v2 and v3: Simulated DDoS Flow Records and Gateway Packet Captures with Recorded Generating Factors", DOI 10.5281/zenodo.25371754.

`CHANGES.md` states how this repository was derived from the development repository.
