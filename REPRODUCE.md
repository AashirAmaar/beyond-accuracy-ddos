# Reproduction list

Every result in the paper comes from one of the runs below. Each run was made by `run.py` from a clean commit of the private
development repository (column *commit*); this public repository is a snapshot of that history at `702b7e7`.
Later stages read earlier runs by folder name under `results/`, so keep the folder names when re-running.
Paths are shown relative to the repository root; `python` is `.venv/bin/python` (or `.venv-dl/bin/python` for PyTorch stages).

The NS3-DDoSBench v2 and v3 data are on Zenodo, "NS3-DDoSBench v2 and v3: Simulated DDoS Flow Records and Gateway Packet Captures with Recorded Generating Factors", DOI
[10.5281/zenodo.25371754](https://doi.org/10.5281/zenodo.25371754). Place them as follows: `NS3-DDoSBench_v2_records.parquet` as
`data/v2/v2.parquet` and `NS3-DDoSBench_v2_scenarios.csv` as `data/v2/scenarios.csv`; extract the v3 tars into the run
folders that the generation runs below produced, dropping the top folder of each tar:
```
mkdir -p results/2026-11-25_EXP15_nsb2p_dev results/2026-11-26_EXP15_nsb2p_sealed
tar -xf NS3-DDoSBench_v3_dev.tar -C results/2026-11-25_EXP15_nsb2p_dev --strip-components=1
tar -xf NS3-DDoSBench_v3_sealed.tar -C results/2026-11-26_EXP15_nsb2p_sealed --strip-components=1
(cd results/2026-11-25_EXP15_nsb2p_dev && sha256sum -c --quiet SHA256SUMS)
(cd results/2026-11-26_EXP15_nsb2p_sealed && sha256sum -c --quiet SHA256SUMS)
```
The v3 files can also be regenerated with the two `EXP15_nsb2p` generation runs below.

| Run folder | Commit | Stages |
|---|---|---|
| `2026-11-16_EXP01_generator_checks` | `6bbc8e7` | flows, exp01 |
| `2026-11-16_EXP01b_instrumented` | `8525edb` | exp01b |
| `2026-11-16_EXP03_imbalance` | `e14e586` | imbalance |
| `2026-11-16_EXP05_feature_profiles` | `400e9ff` | feature_profiles |
| `2026-11-16_EXP06_ablation` | `ccb47d5` | ablation |
| `2026-11-16_EXP12_transformer_released` | `643eee2` | transformer |
| `2026-11-19_EXP02_inference_cost` | `5d97f9c` | inference_cost |
| `2026-11-19_EXP04_legit_tcp` | `a0a9f80` | legit_tcp |
| `2026-11-19_EXP06_ablation_v2` | `d5db761` | ablation_v2 |
| `2026-11-19_EXP07_methods_reruns_r2` | `c832baa` | methods_reruns |
| `2026-11-19_EXP08_build_v2` | `b01e57b` | build_v2 |
| `2026-11-19_EXP08_v2_generation` | `a0a9f80` | v2_generate |
| `2026-11-19_EXP09a_framework_v2` | `9604acc` | framework_v2 |
| `2026-11-19_EXP09a_framework_v2_active` | `d5db761` | framework_v2 |
| `2026-11-19_EXP11_uda_original_to_hard_udp` | `a0a9f80` | uda |
| `2026-11-19_EXP11_uda_v2udp_to_v2syn` | `d5db761` | uda |
| `2026-11-20_EXP06_ablation_v2_active` | `f7be718` | ablation_v2 |
| `2026-11-20_EXP09a_v2_nobytes_active` | `f7be718` | framework_v2 |
| `2026-11-20_EXP09b_cicddos2019_models` | `721444e` | cicddos2019_models |
| `2026-11-20_EXP11_uda_original_to_hard_udp_active` | `f7be718` | uda |
| `2026-11-20_EXP12_transformer_v2_S4wnb` | `994741d` | transformer_v2 |
| `2026-11-20_EXP12_transformer_v2_S4wnb_active` | `994741d` | transformer_v2 |
| `2026-11-23_EXP13_writing_derivations` | `9f9ba1a` | writing_derivations |
| `2026-11-23_EXP13b_released_ba` | `9e22181` | released_ba |
| `2026-11-23_EXP14_queue_check` | `66893e8` | queue_check |
| `2026-11-23_figures_revision_r6` | `9f9ba1a` | figures_revision |
| `2026-11-25_EXP15_nsb2p_dev` | `b7667ce` | v2p_generate |
| `2026-11-25_EXP15_nsb2p_dev_checks_r2` | `5fc320e` | v2p_dev_checks |
| `2026-11-26_EXP15_nsb2p_sealed` | `349d527` | v2p_generate |
| `2026-11-27_EXP16_tune_card_r2` | `f735837` | card_train |
| `2026-11-27_EXP17_tune_LogReg_r2` | `f735837` | nsb2p_tabular |
| `2026-11-30_EXP16_final_selection` | `3eff1b5` | nsb2p_selection |
| `2026-11-30_EXP17_tune_kitsune_15of19` | `3eff1b5` | kitsune |
| `2026-12-01_EXP16b_card_v2_criteria_val_all` | `7d6d0d8` | nsb2p_criteria |
| `2026-12-01_EXP16b_card_v2_tune` | `5b793b3` | card_v2 |
| `2026-12-01_EXP16c_criteria_val` | `0d416e8` | nsb2p_criteria |
| `2026-12-01_EXP19_c4` | `7e5ee5f` | exp19_inputs |
| `2026-12-01_EXP19_features` | `7e5ee5f` | capture_features |
| `2026-12-01_EXP19_report` | `7e5ee5f` | exp19_report |
| `2026-12-05_EXP19r_check_scores` | `919a8d8` | exp19r |
| `2026-12-05_EXP19r_diff_report` | `919a8d8` | exp19r |
| `2026-12-05_EXP19r_report` | `919a8d8` | exp19_report |
| `2026-12-12_EXP18_cic_killed1` | `09aab1e` | exp18 |
| `2026-12-12_EXP18_cic_r2` | `9d0a6f9` | exp18 |
| `2026-12-14_figures_revision_r11` | `cf0536c` | figures_revision |
| `2026-12-14_figures_revision_r9` | `afc8a73` | figures_revision |
| `2026-12-14_tcp_ntcp5_ranges` | `356e550` | tcp_ntcp5 |
| `2026-12-16_figures_revision_r13` | `681e978` | figures_revision |
| `review_2026-11-09` | `19af170` | figures, tables |

## Commands as recorded

### `2026-11-16_EXP01_generator_checks`
```
.venv/bin/python analysis/flows.py --out results/2026-11-16_EXP01_generator_checks/flows.parquet
.venv/bin/python analysis/exp01_checks.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --out results/2026-11-16_EXP01_generator_checks
```

### `2026-11-16_EXP01b_instrumented`
```
.venv/bin/python analysis/exp01_instrumented.py --out results/2026-11-16_EXP01b_instrumented
```

### `2026-11-16_EXP03_imbalance`
```
.venv/bin/python analysis/imbalance.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --out results/2026-11-16_EXP03_imbalance
```

### `2026-11-16_EXP05_feature_profiles`
```
.venv/bin/python analysis/feature_profiles.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --out results/2026-11-16_EXP05_feature_profiles
```

### `2026-11-16_EXP06_ablation`
```
.venv/bin/python analysis/ablation.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --out results/2026-11-16_EXP06_ablation
```

### `2026-11-16_EXP12_transformer_released`
```
.venv-dl/bin/python analysis/transformer.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --out results/2026-11-16_EXP12_transformer_released
```

### `2026-11-19_EXP02_inference_cost`
```
.venv/bin/python analysis/inference_cost.py --transformer results/2026-11-16_EXP12_transformer_released/model_42.pt --out results/2026-11-19_EXP02_inference_cost
```

### `2026-11-19_EXP04_legit_tcp`
```
.venv/bin/python analysis/legit_tcp.py --flows results/2026-11-16_EXP01_generator_checks/flows.parquet --instrumented results/2026-11-16_EXP01b_instrumented/g1g3_summary.csv --out results/2026-11-19_EXP04_legit_tcp
```

### `2026-11-19_EXP06_ablation_v2`
```
.venv/bin/python analysis/ablation.py --versions v2 --out results/2026-11-19_EXP06_ablation_v2 --threads 4
```

### `2026-11-19_EXP07_methods_reruns_r2`
```
.venv/bin/python analysis/methods_reruns.py --out results/2026-11-19_EXP07_methods_reruns_r2
```

### `2026-11-19_EXP08_build_v2`
```
.venv/bin/python analysis/build_v2.py --gen results/2026-11-19_EXP08_v2_generation --out results/2026-11-19_EXP08_build_v2
```

### `2026-11-19_EXP08_v2_generation`
```
.venv/bin/python analysis/v2_generate.py --out results/2026-11-19_EXP08_v2_generation
```

### `2026-11-19_EXP09a_framework_v2`
```
.venv/bin/python analysis/framework_v2.py --out results/2026-11-19_EXP09a_framework_v2 --threads 8
```

### `2026-11-19_EXP09a_framework_v2_active`
```
.venv/bin/python analysis/framework_v2.py --out results/2026-11-19_EXP09a_framework_v2_active --labels active --poolings pooled --threads 8
```

### `2026-11-19_EXP11_uda_original_to_hard_udp`
```
.venv-dl/bin/python analysis/uda.py --source original --target hard_udp --threads 4 --out results/2026-11-19_EXP11_uda_original_to_hard_udp
```

### `2026-11-19_EXP11_uda_v2udp_to_v2syn`
```
.venv-dl/bin/python analysis/uda.py --out results/2026-11-19_EXP11_uda_v2udp_to_v2syn --source 'v2:attack_kind=='"'"'udp'"'"'' --target 'v2:attack_kind=='"'"'syn'"'"'' --threads 4
```

### `2026-11-20_EXP06_ablation_v2_active`
```
.venv/bin/python analysis/ablation.py --versions v2 --out results/2026-11-20_EXP06_ablation_v2_active --labels active --threads 4
```

### `2026-11-20_EXP09a_v2_nobytes_active`
```
.venv/bin/python analysis/framework_v2.py --out results/2026-11-20_EXP09a_v2_nobytes_active --parts colaudit,grid --poolings pooled --settings S4wnb,S4nb --labels active --threads 8
```

### `2026-11-20_EXP09b_cicddos2019_models`
```
.venv/bin/python -I analysis/cicddos2019_models.py --out results/2026-11-20_EXP09b_cicddos2019_models --threads 8
```

### `2026-11-20_EXP11_uda_original_to_hard_udp_active`
```
.venv-dl/bin/python analysis/uda.py --out results/2026-11-20_EXP11_uda_original_to_hard_udp_active --source original --target hard_udp --labels active --threads 4
```

### `2026-11-20_EXP12_transformer_v2_S4wnb`
```
.venv-dl/bin/python analysis/transformer.py --version v2 --out results/2026-11-20_EXP12_transformer_v2_S4wnb --features S4wnb --labels original --threads 8
```

### `2026-11-20_EXP12_transformer_v2_S4wnb_active`
```
.venv-dl/bin/python analysis/transformer.py --version v2 --out results/2026-11-20_EXP12_transformer_v2_S4wnb_active --features S4wnb --labels active --threads 8
```

### `2026-11-23_EXP13_writing_derivations`
```
.venv/bin/python analysis/writing_derivations.py --out results/2026-11-23_EXP13_writing_derivations
```

### `2026-11-23_EXP13b_released_ba`
```
.venv/bin/python analysis/released_ba.py --out results/2026-11-23_EXP13b_released_ba
```

### `2026-11-23_EXP14_queue_check`
```
.venv/bin/python analysis/queue_check.py --out results/2026-11-23_EXP14_queue_check
```

### `2026-11-23_figures_revision_r6`
```
.venv/bin/python analysis/figures_revision.py --out results/2026-11-23_figures_revision_r6
```

### `2026-11-25_EXP15_nsb2p_dev`
```
.venv/bin/python analysis/v2p_generate.py --out results/2026-11-25_EXP15_nsb2p_dev --split dev --jobs 8 --zstd-level 9
```

### `2026-11-25_EXP15_nsb2p_dev_checks_r2`
```
.venv/bin/python analysis/v2p_dev_checks.py --out results/2026-11-25_EXP15_nsb2p_dev_checks_r2 --gen results/2026-11-25_EXP15_nsb2p_dev --feat results/2026-11-25_EXP15_nsb2p_dev_features
```

### `2026-11-26_EXP15_nsb2p_sealed`
```
.venv/bin/python analysis/v2p_generate.py --out results/2026-11-26_EXP15_nsb2p_sealed --split sealed --jobs 4 --zstd-level 9
```

### `2026-11-27_EXP16_tune_card_r2`
```
.venv/bin/python analysis/card_train.py --out results/2026-11-27_EXP16_tune_card_r2 tune --method card --sub results/2026-11-27_EXP16_card_sub_r2 --ref results/2026-11-27_EXP17_tune_RF-history_r2
```

### `2026-11-27_EXP17_tune_LogReg_r2`
```
.venv/bin/python analysis/nsb2p_tabular.py --out results/2026-11-27_EXP17_tune_LogReg_r2 tune --model LogReg --input nolen --ref results/2026-11-27_EXP17_tune_RF-history_r2
```

### `2026-11-30_EXP16_final_selection`
```
.venv/bin/python analysis/nsb2p_selection.py --out results/2026-11-30_EXP16_final_selection --tuned results/2026-11-27_EXP17_tune_RF-history_r2 results/2026-11-27_EXP16_tune_card_r2 results/2026-11-27_EXP16_tune_count_r2 results/2026-11-27_EXP17_tune_entropy_r2 results/2026-11-27_EXP17_tune_transformer_r2 results/2026-11-27_EXP17_tune_XGBoost_r2 results/2026-11-27_EXP17_tune_LightGBM_r2 results/2026-11-27_EXP17_tune_CatBoost_r2 results/2026-11-27_EXP17_tune_LogReg_r2 results/2026-11-27_EXP17_tune_RF_r2 results/2026-11-27_EXP17_tune_lucid_r2 results/2026-11-27_EXP17_tune_seccdan_r2 results/2026-11-30_EXP17_tune_kitsune_15of19 results/2026-11-27_EXP17_tune_iforest_r2
```

### `2026-11-30_EXP17_tune_kitsune_15of19`
```
.venv/bin/python analysis/baselines/kitsune_method.py --out results/2026-11-30_EXP17_tune_kitsune_15of19 tune --cached-only --ref results/2026-11-27_EXP17_tune_RF-history_r2 --jobs 1
```

### `2026-12-01_EXP16b_card_v2_criteria_val_all`
```
.venv/bin/python analysis/nsb2p_criteria.py --out results/2026-12-01_EXP16b_card_v2_criteria_val_all --eval-role val --card card_v2 --scores results/2026-12-01_EXP16b_card_v2_final_val_calib_none results/2026-12-01_EXP16b_card_v2_final_val_card_v2 results/2026-12-01_EXP16b_card_v2_final_val_noSA results/2026-12-01_EXP16b_card_v2_final_val_RF results/2026-12-01_EXP16b_card_v2_final_val_RF_COH results/2026-12-01_EXP16b_card_v2_final_val_RF_HS results/2026-12-01_EXP16b_card_v2_final_val_RF_HSc results/2026-12-01_EXP16b_card_v2_final_val_RF_RESP results/2026-11-30_EXP16_final_RF-history results/2026-11-30_EXP16_final_transformer results/2026-11-30_EXP16_final_count_frozen results/2026-11-30_EXP16_final_card
```

### `2026-12-01_EXP16b_card_v2_tune`
```
.venv/bin/python analysis/card_v2.py --out results/2026-12-01_EXP16b_card_v2_tune tune --elem results/2026-12-01_EXP16b_card_v2_extract --audit results/2026-12-01_EXP16b_card_v2_audit --ref results/2026-11-27_EXP17_tune_RF-history_r2
```

### `2026-12-01_EXP16c_criteria_val`
```
.venv/bin/python analysis/nsb2p_criteria.py --out results/2026-12-01_EXP16c_criteria_val --eval-role val --card card_v2_calib_none --scores results/2026-12-01_EXP16b_card_v2_final_val_calib_none results/2026-12-01_EXP16b_card_v2_final_val_card_v2 results/2026-12-01_EXP16c_final_val_RF results/2026-12-01_EXP16c_final_val_RF_HS results/2026-12-01_EXP16c_final_val_RF_HSc results/2026-12-01_EXP16c_final_val_RF_RESP results/2026-12-01_EXP16c_final_val_RF_COH results/2026-12-01_EXP16c_final_val_RF_PH results/2026-12-01_EXP16c_final_val_nopop results/2026-12-01_EXP16c_final_val_nowin results/2026-12-01_EXP16c_final_val_nocoh results/2026-11-30_EXP16_final_RF-history results/2026-11-30_EXP16_final_transformer results/2026-11-30_EXP16_final_count_frozen results/2026-11-30_EXP16_final_card
```

### `2026-12-01_EXP19_c4`
```
.venv/bin/python analysis/exp19_inputs.py --out results/2026-12-01_EXP19_c4 c4pick --feat results/2026-12-01_EXP19_features --ids results/2026-12-01_EXP19_inputs/ids_c4cand.txt
```

### `2026-12-01_EXP19_features`
```
.venv/bin/python analysis/capture_features.py --out results/2026-12-01_EXP19_features --sim results/2026-11-26_EXP15_nsb2p_sealed/sim --ids results/2026-12-01_EXP19_inputs/ids_feat.txt --jobs 6
```

### `2026-12-01_EXP19_report`
```
.venv/bin/python analysis/exp19_report.py --out results/2026-12-01_EXP19_report --scores results/2026-12-01_EXP19_final_card_v2_calib_none results/2026-12-01_EXP19_final_card_v2 results/2026-12-01_EXP19_final_v2n_nopop results/2026-12-01_EXP19_final_v2n_nowin results/2026-12-01_EXP19_final_v2n_noC results/2026-12-01_EXP19_final_v2n_RF results/2026-12-01_EXP19_final_RF-history results/2026-12-01_EXP19_final_transformer results/2026-12-01_EXP19_final_count_frozen results/2026-12-01_EXP19_final_count results/2026-12-01_EXP19_final_RF_nolen results/2026-12-01_EXP19_final_XGBoost_nolen results/2026-12-01_EXP19_final_LightGBM_nolen results/2026-12-01_EXP19_final_CatBoost_nolen results/2026-12-01_EXP19_final_LogReg_nolen results/2026-12-01_EXP19_final_entropy results/2026-12-01_EXP19_final_iforest_masked results/2026-12-01_EXP19_final_lucid_masked results/2026-12-01_EXP19_final_seccdan_masked results/2026-12-01_EXP19_final_lucid_raw results/2026-12-01_EXP19_final_seccdan_raw results/2026-12-01_EXP19_final_seccdan_adapt_masked results/2026-12-01_EXP19_final_seccdan_adapt_raw results/2026-12-01_EXP19_final_Kitsune_masked results/2026-12-01_EXP19_final_Kitsune_raw --eval-units results/2026-12-01_EXP19_units/units.parquet --eval-role test --eval-name sealed --criteria results/2026-12-01_EXP19_criteria --audit results/2026-12-01_EXP19_audit_v2 --timing results/2026-12-01_EXP19_timing --kitsune-pair results/2026-12-01_EXP17_masked_sanity_kitsune
```

### `2026-12-05_EXP19r_check_scores`
```
.venv/bin/python analysis/exp19r.py --out results/2026-12-05_EXP19r_check_scores check_scores --old results/2026-12-01_EXP19_final_transformer --new results/2026-12-05_EXP19r_final_transformer_s789 --units results/2026-12-01_EXP19_units/units.parquet --seed 789 --collided-with 456
```

### `2026-12-05_EXP19r_diff_report`
```
.venv/bin/python analysis/exp19r.py --out results/2026-12-05_EXP19r_diff_report diff_report --old-report results/2026-12-01_EXP19_report --new-report results/2026-12-05_EXP19r_report --old-criteria results/2026-12-01_EXP19_criteria --new-criteria results/2026-12-05_EXP19r_criteria
```

### `2026-12-05_EXP19r_report`
```
.venv/bin/python analysis/exp19_report.py --out results/2026-12-05_EXP19r_report --scores results/2026-12-01_EXP19_final_card_v2_calib_none results/2026-12-01_EXP19_final_card_v2 results/2026-12-01_EXP19_final_v2n_nopop results/2026-12-01_EXP19_final_v2n_nowin results/2026-12-01_EXP19_final_v2n_noC results/2026-12-01_EXP19_final_v2n_RF results/2026-12-01_EXP19_final_RF-history results/2026-12-05_EXP19r_final_transformer results/2026-12-01_EXP19_final_count_frozen results/2026-12-01_EXP19_final_count results/2026-12-01_EXP19_final_RF_nolen results/2026-12-01_EXP19_final_XGBoost_nolen results/2026-12-01_EXP19_final_LightGBM_nolen results/2026-12-01_EXP19_final_CatBoost_nolen results/2026-12-01_EXP19_final_LogReg_nolen results/2026-12-01_EXP19_final_entropy results/2026-12-01_EXP19_final_iforest_masked results/2026-12-01_EXP19_final_lucid_masked results/2026-12-01_EXP19_final_seccdan_masked results/2026-12-01_EXP19_final_lucid_raw results/2026-12-01_EXP19_final_seccdan_raw results/2026-12-01_EXP19_final_seccdan_adapt_masked results/2026-12-01_EXP19_final_seccdan_adapt_raw results/2026-12-01_EXP19_final_Kitsune_masked results/2026-12-01_EXP19_final_Kitsune_raw --eval-units results/2026-12-01_EXP19_units/units.parquet --eval-role test --eval-name sealed --criteria results/2026-12-05_EXP19r_criteria --audit results/2026-12-01_EXP19_audit_v2 --timing results/2026-12-01_EXP19_timing --kitsune-pair results/2026-12-01_EXP17_masked_sanity_kitsune
```

### `2026-12-12_EXP18_cic_killed1`
Interrupted first attempt, not cited for any number; it ran under the folder name `2026-12-12_EXP18_cic` and was renamed
`2026-12-12_EXP18_cic_killed1` after the interruption. The single run of record is `2026-12-12_EXP18_cic_r2` below.
```
.venv/bin/python -I analysis/exp18_cic.py --out results/2026-12-12_EXP18_cic_killed1 extract --jobs 1
```

### `2026-12-12_EXP18_cic_r2`
```
.venv/bin/python -I analysis/exp18_cic.py --out results/2026-12-12_EXP18_cic_r2 report
```

### `2026-12-14_figures_revision_r11`
```
.venv/bin/python analysis/figures_revision.py --out results/2026-12-14_figures_revision_r11 --only tcp,profiles,labels,transformer,uda,latency,correlation,alarms,card,cic
```

### `2026-12-14_figures_revision_r9`
```
.venv/bin/python analysis/figures_revision.py --out results/2026-12-14_figures_revision_r9 --only labels,transformer,uda,latency,topology,alarms,card,cic
```

### `2026-12-14_tcp_ntcp5_ranges`
```
.venv/bin/python analysis/tcp_ntcp5_ranges.py --out results/2026-12-14_tcp_ntcp5_ranges
```

### `2026-12-16_figures_revision_r13`
```
.venv/bin/python analysis/figures_revision.py --out results/2026-12-16_figures_revision_r13 --only tcp,transformer,uda,alarms,envelope,criteria
```

### `review_2026-11-09`
```
.venv/bin/python analysis/figures.py --out results/review_2026-11-09/figures
.venv/bin/python analysis/tables.py results/review_2026-11-09
```

## Commits these runs were made from (private development history)

- `09aab1e`: 1 run(s)
- `0d416e8`: 1 run(s)
- `19af170`: 1 run(s)
- `349d527`: 1 run(s)
- `356e550`: 1 run(s)
- `3eff1b5`: 2 run(s)
- `400e9ff`: 1 run(s)
- `5b793b3`: 1 run(s)
- `5d97f9c`: 1 run(s)
- `5fc320e`: 1 run(s)
- `643eee2`: 1 run(s)
- `66893e8`: 1 run(s)
- `681e978`: 1 run(s)
- `6bbc8e7`: 1 run(s)
- `721444e`: 1 run(s)
- `7d6d0d8`: 1 run(s)
- `7e5ee5f`: 3 run(s)
- `8525edb`: 1 run(s)
- `919a8d8`: 3 run(s)
- `9604acc`: 1 run(s)
- `994741d`: 2 run(s)
- `9d0a6f9`: 1 run(s)
- `9e22181`: 1 run(s)
- `9f9ba1a`: 2 run(s)
- `a0a9f80`: 3 run(s)
- `afc8a73`: 1 run(s)
- `b01e57b`: 1 run(s)
- `b7667ce`: 1 run(s)
- `c832baa`: 1 run(s)
- `ccb47d5`: 1 run(s)
- `cf0536c`: 1 run(s)
- `d5db761`: 3 run(s)
- `e14e586`: 1 run(s)
- `f735837`: 2 run(s)
- `f7be718`: 3 run(s)
