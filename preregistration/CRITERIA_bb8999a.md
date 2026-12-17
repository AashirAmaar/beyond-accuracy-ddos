# Frozen success criteria for CARD in Paper 1B (NSB-2P final run)

Frozen 2026-11-25, before any sealed scenario exists and before any CARD model is trained. The sha256 of this file is
the key of `analysis/sealed_guard.py` (`NSB_FINAL_RUN`): sealed data can be read only with this exact file. The
decisions behind it are in `experiments/METHOD_PLAN.md` (D1–D25). An amendment before the final run is a new
committed version of this file with its reason in `memory/decisions.md` (the key changes with it); after the final
run there are no amendments. A criterion that fails is reported as failed; the framework results stand on their own.

**Amendment 1 (2026-11-27, before the final run; D33, `memory/decisions.md`):** C5 (ii) names the volume group by
column; the author ruled that the population counts `active_flows`, `new_flows_2s`, `departed_flows_2s` are not
volume. Nothing else changed. Previous version sha256 `0262864407f5f05f7e8e9cd9e566c04f532bd18d472c7fb9cdde9c843ab123d4`.

**Amendment 2 (2026-12-01, before the final run; D35, `memory/decisions.md`):** A.4 scores CARD (from now on CARD v2,
EXP16b, `experiments/EXP16b_card_v2.md`) on RF-history's elements, the host's 5-tuple flow-windows of window k, instead
of host-pair flow-bins. Author's reason: a fair comparison on identical elements for CARD and RF-history. Made after
the dev rehearsal and EXP16b's validation results were seen. The count-only detector keeps host-pair flow-bins.
Nothing else changed. Previous version sha256 `6733f66b6e579974bd43c241c97cea065ef00aaf3e9171f7fa5db10d293ce0df`.

**Amendment 3 (2026-12-01, before the final run; D36, `memory/decisions.md`):** C4 and C5 (ii) apply to CARD v2. C4
times CARD v2's full feature computation from the per-flow 100-ms counters plus inference; C5 (ii) audits CARD v2's
input columns on CARD v2's elements (A.4), names CARD v2's volume group by column and states the seed rule. Author's
reason: the budget and the audit must cover the method that is tested. Made after EXP16b/EXP16c's validation results
were seen. Nothing else changed. Previous version sha256
`76b0ac07e039b4daeea484a1fb06ff0296166ecd03dc00a5fec9ac24636a55ec`.

## A. Data, labels, unit of evaluation

1. **Test data:** NSB-2P-sealed (simulation seeds 3, 4; 1,440 scenarios: main + low-load part, queue fqcodel and
   fifo100), generated with the same generator commit as NSB-2P-dev. Development, tuning and validation use
   NSB-2P-dev (seeds 1, 2) only. Monitoring point: the **gateway** capture.
2. **Unit:** (source host → server, 1-s window k), for every host that sent at least one IP datagram to the server
   in window k at the gateway (capture-point records; no zero-traffic units, D22). Windows k ≥ 2 only (t ≥ 2.0 s:
   no attack starts earlier; Kitsune trains on t < 2.0 s, D15); the same units for every method.
3. **Labels (activity-aware, D17):** a unit is attack when the host is an attacker of the scenario (its own window
   file); it exists only if the host sent traffic in that window. Classes: attack; benign TCP (TCP clients);
   benign UDP (VoIP and video hosts).
4. **Unit score:** each method's score of the unit is the maximum of its scores over its own elements that fall in
   the unit: CARD (v2, amendment 2), RF-history, Transformer: the host's 5-tuple flow-windows of window k; the
   count-only detector: host-pair flow-bins of the window; LUCID: fragments with a packet in window k; Sec-CDAN:
   biflows with one of their scored (first 20) packets in window k; Kitsune: the host's packets in window k.

## B. Splits and statistics

1. **Configuration groups:** the 720 (part × configuration × queue) groups of the NSB-2P grid; the two simulation
   seeds of a group are the same group.
2. **Split seeds** 42, 123, 456, 789, 1024 (`analysis/common.SEEDS`). Per split seed: 20% of the groups are test
   groups, 80% training groups, drawn at random within each stratum part × attack kind × queue; of the training groups,
   20% (same rule, same seed) are validation groups. Models are fit on the **dev** scenarios of the training groups;
   thresholds and any early stopping use the **dev** scenarios of the validation groups; metrics are computed on the
   **sealed** scenarios of the test groups (unseen configurations and unseen simulation seeds). Model seed 42.
3. **Statistic:** mean and across-split-seed SD of each metric. "Better by more than one seed SD" = the difference of
   the two means exceeds the larger of the two SDs.
4. **Inputs of the comparators:** RF-history and the Transformer (EXP12 designs) use the capture-point 1-s flow-window
   features of `analysis/capture_features.py` **without the `length` group** (D16), like CARD (packets mode, D19).
   The count-only detector (D24): gradient-boosted trees (`sklearn` HistGradientBoostingClassifier, default settings,
   random_state 42) on the flow's own 20 per-bin packet counts of the last 2 s (CARD channel c1), nothing else.

## C. Primary criteria

1. **Benign-UDP false alarms at matched recall.** On the validation groups, RF-history's attack recall at its
   threshold 0.5 sets the target recall; every method's threshold is set on validation to reach that recall.
   Metric: benign-UDP FPR on the test units. **Pass:** CARD's benign-UDP FPR is lower than RF-history's and the
   Transformer's by more than one seed SD, **and** at most 0.7 × the lower of the two means. (The NSB-2 reference
   values of EXP13 are not comparable: different records and features, D22.)
2. **Weak-flood recall.** Separate models fit on the **main-part** training groups only. Threshold on validation
   (main part) at 1% benign FPR (all benign units). Metric: attack recall on the **low-load** test units (mean
   offered attack load ≤ 0.5 × capacity; SYN ≤ 50% of backlog capacity, D9). **Pass:** CARD's recall is higher than
   RF-history's, the Transformer's **and the count-only detector's** by more than one seed SD each.
   Reported with it: recall per low-load attack kind (UDP, SYN) and the count-only value lookup on the low-load units
   (D23).
3. **No regression.** At the criterion-1 operating points: CARD's balanced accuracy is not below RF-history's by more
   than one seed SD, and CARD's benign-TCP FPR is not above RF-history's by more than one seed SD.
4. **Budget (D20; amendment 3).** CARD v2's full feature computation from the window's 100-ms per-flow counters
   (`analysis/card_v2_online.py`: RF-history's flow-window features of window k with their k−1, k−2 lags, the
   handshake features over windows k−2..k, and the responsiveness, cohort and window features of
   `analysis/card_online.py`, 10 bin updates) plus inference of all units of the window, one CPU thread, on this machine (i7-11800H) with no
   other load, on the sealed scenario with the most host-pair flows toward the server: **p99 over its 1-s windows ≤
   100 ms.** Reported, not a pass condition: raw-packet extraction throughput (packets/s per core) of every method.
5. **Shortcut audit, non-volume cues (D23).** **Pass** requires all of:
   (i) CARD's input columns contain no packet-length or byte quantity, no fragment field, no address, port, or
   time / window index (checked from the column list of the frozen code);
   (ii) (amendment 3) every CARD v2 input column (`analysis/card_v2.py`, groups RF, HS, RESP, COH) outside the
   volume group has held-out value-lookup BA ≤ 0.90 on CARD v2's elements of the test units (5-tuple flow-windows,
   A.4), **in every split seed** (EXP09a rule: a value never seen among benign training flow-windows of the same
   protocol → attack). Volume group of CARD v2 (by column) = `seq_c7_t19`, `seq_c9_t19`, `w_load_mean`,
   `w_load_max`, `w_load_change` (the volume-group columns of `analysis/card_online.py` that CARD v2 keeps); their
   dependence is judged by criterion 2, with the count-only lookup reported on the low-load units. Every other CARD
   v2 input column, including RF-history's count columns, the handshake columns and the population counts
   `w_active_flows`, `w_new_flows_2s`, `w_departed_flows_2s` (D33), is held to the 0.90 bound.
   Reported next to CARD, no threshold: protocol-only baseline BA (D21), position-probe BA (window index), and for
   LUCID, Sec-CDAN and Kitsune the difference between raw and masked input (D16: SYN length, fragments).

## D. Secondary results (reported in full, no pass condition)

Every baseline (RF, XGBoost, LightGBM, CatBoost, LogReg, RF-history, Transformer, count-only, entropy, online
isolation forest, LUCID, Sec-CDAN, Kitsune on the sealed subset drawn by the rule of `KITSUNE_SUBSET.md`; Chronos only
if implemented before the final run), each on raw and on masked / no-length input where it applies; bytes-mode CARD
(D19: what bytes add, with the byte lookups); the two queue arms separately (between-scenario comparison, D18); the
server capture point; public datasets (CIC-DDoS2019, CIC-IDS2017) at operating points fixed on their own development
parts; UDA on UDP → SYN.
