# How this repository was built

**Source:** the private development repository, commit `702b7e7` (2026-12-17), taken with `git archive` (no
uncommitted file). The runs behind the paper were made from 35 earlier commits of that history; `REPRODUCE.md` lists
each run with its commit and command.

**Included unchanged:** `run.py`, `environment.txt`, `environment-dl.txt`, `sim/` (ns-3 programs of the three
versions), `figures/tikz/`, `analysis/` (except the files below), `experiments/nsb2p/` (success criteria, baseline
specification, Kitsune subset rule, scenario lists and splits).

**Added:** `README.md`, `REPRODUCE.md` (generated from the runs' `run_info.json`, absolute paths made relative),
`CHANGES.md`, `LICENSE` (MIT, as NS3-DDoSBench), `LICENSE-DATA` (CC BY 4.0, as NS3-DDoSBench), `.gitignore`,
`preregistration/` (the four committed versions of the success criteria, extracted with `git show`),
`experiments/v2/scenarios.csv` (the v2 scenario table, the same file as on Zenodo, sha256 `2b25bbc4…80b3b91b2`),
`analysis/card_reference.py` and `analysis/rocket.py` (below).

**Excluded from the development repository:** project notes and assistant configuration (`AGENTS.md`, `CLAUDE.md`,
`PROJECT_STATE.md`, `memory/`, `.claude/`), internal documents (`docs/`, `experiments/*.md` plans and drafts,
`siblings/README.md`, the old `README.md`), the original Colab notebook export `analysis/colab_untitled12.py` (contains a
private Google Drive link and paths) and its timing check `analysis/notebook_timing.py`, and the job scripts of an
interrupted run (`analysis/lanes/2026-11-27_interrupted/`).

**Vendored code.** Three functions and one class came from the authors' earlier, unpublished CARD feature code and were
imported from a local sibling folder. They are now copied here verbatim under neutral module names, so this
repository has no such dependency:
- `analysis/card_reference.py`: `rolling_corr` and `cohort`, used only by `card_online.batch_reference` and
  `card_online.check` (the agreement check between online and batch values);
- `analysis/rocket.py`: `seq_array`, `_Base` and `Rocket` (ROCKET, Dempster et al. 2020), used only by design C4 of
  `card_train.py` (a candidate that was not selected). One error message was reworded.
**Checks (2026-12-17, before the first commit):**
- The vendored functions return identical outputs to the originals on random inputs (`rolling_corr` over 20 settings,
  `cohort` over 3 flow sets, `Rocket` fit and scores with 50 kernels).
- `python3 run.py --stages card_online --args "--bins <v3 dev features> --ids <2 ids> --check"` on
  `nsb2p_dev_fifo100_main_udp_tcp5_att100_500Kbps_pkt1024_constant_bglow_seed1` and
  `nsb2p_dev_fifo100_lowload_syn_tcp20_att10_tot10pps_bursty_bghigh_seed1`: online and batch values agree on every
  row (7,640 and 4,069 flow-bins matched; largest difference 2.8e-14).
- `python3 run.py --stages flows` with `NSB_PER_SCENARIO` set to the per-scenario outputs: the flow table
  (868,536 rows) is identical to the one of run `2026-11-16_EXP01_generator_checks`.

**Edited** (code unchanged except the import lines and data paths named here):
- `analysis/card_online.py`, `analysis/card_train.py`, `analysis/capture_features.py`: imports of the vendored modules;
  comments that cited the earlier code by its folder name now say "the batch code" or "CARD's earlier offline flow bins".
- `analysis/flows.py`, `analysis/exp01_instrumented.py`: the released per-scenario outputs are read from
  `data/per_scenario/` (or `$NSB_PER_SCENARIO`) instead of a private sibling folder.
- `experiments/nsb2p/SPEC_entropy_iforest.md`: two paths to private copies of the cited papers removed (citations kept).
- `analysis/exp18_cic.py` line 690: one comment (an internal attribution removed; code unchanged).
- `REPRODUCE.md`: the interrupted EXP18 run is listed under its current folder name `2026-12-12_EXP18_cic_killed1`.

**Not edited, so that their recorded checksums still hold:** `sim/*.cc` (the v3 generator's sha256 is recorded with
the data) and `experiments/nsb2p/CRITERIA.md` and `preregistration/` (the sealed guard keys on the criteria's sha256).

**Known references that remain:**
- Comments in `analysis/common.py`, `figures.py`, `shap_s4.py`, `tables.py` and `transfer.py` cite the excluded Colab
  export by line number.
- `analysis/exp18_cic.py` defaults `--data` to the authors' external drive (`/mnt/jesis/CICDDoS2019`); pass `--data`.

**Later changes:**
- 2026-12-21: Zenodo DOI 10.5281/zenodo.25371754 and record title added to `README.md`; `REPRODUCE.md` says where
  to place the v2 files and how to extract the v3 tars into their run folders.
