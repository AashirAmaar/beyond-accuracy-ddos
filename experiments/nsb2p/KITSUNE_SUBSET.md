# Kitsune subset of NSB-2P-dev (decision D14; spec written 2026-11-25, before the draw)

Kitsune (official `ymirsky/Kitsune-py`, 7c8ea51) processes every packet of a capture in time order in pure Python:
**2,566 packets/s** on one core with tshark parsing (pilot pD gateway capture, 309,212 packets, 121 s, 2026-11-25,
dev, not citable; 1,627 packets/s with scapy parsing before tshark was installed). NSB-2P-dev has about 1,611 M
gateway packets (expected, `v2p_size_estimate.py`), about 175 CPU-hours of Kitsune. It therefore runs on a stratified
subset, fixed here before any scenario is drawn.

## Population and strata

- Population: `experiments/nsb2p/scenarios_dev.csv` (sha256 `db7337af…8fb0`), 1,440 scenarios. Sealed is never drawn
  from here; the final run's subset of sealed follows the same rule with the same seed.
- Cells: queue {fqcodel, fifo100} × part {main, lowload} × attack kind {udp, syn} × attacker-count level (main 100 /
  300 / 1000; low-load 10 / 25 / 50) = **24 cells** of 32–96 scenarios.
- Draw: **k = 4 scenarios per cell**, simple random sampling without replacement within each cell, numpy
  `default_rng(20261125)`, cells in sorted order. 96 scenarios. The other factors (n_tcp, rate, packet size, constant
  / bursty, benign level, seed) are not stratified; their counts in the subset are reported next to the results.
- View: gateway capture (the monitoring point Kitsune is designed for).
- Budget: the expected gateway packets of the drawn subset and the CPU-hours at 2,566 packets/s are written with the
  draw (`kitsune_subset_dev.csv`, `analysis/baselines/kitsune_subset.py`). If the expected cost exceeds 48 CPU-hours,
  the draw is not redone with another seed; the author decides (smaller k for main-grid UDP at 1,000 attackers, or
  more CPU time).

## Open decision for the author (D15): Kitsune's training (grace) period

Kitsune learns its feature map (FM grace, default 5,000 packets) and autoencoders (AD grace, default 50,000 packets)
from the first packets of the stream and assumes they are benign. In NSB-2P the attack starts at U[2, 6] s and the
gateway sees about 14,000 packets per second of benign traffic in the pilots, so the default 55,000 packets reach into
the attack in early-start scenarios. Options:

| | Grace period | Label use | Note |
|---|---|---|---|
| **a (recommended)** | per scenario, every packet before t = 2.0 s (the earliest possible attack start, a property of the generator, the same for every scenario); FM grace = first 10% of those packets, AD grace = the rest | none (a fixed time, not the scenario's attack start) | the usual Kitsune deployment assumption (a clean start-up period); training is short (about 25,000–30,000 packets); report the grace size per scenario |
| b | Kitsune defaults (5,000 + 50,000 packets) | none | trains on attack traffic in early-start and heavy scenarios; contaminated baseline |
| c | train once on benign-only captures, then run on each scenario | none | NSB-2P has no attack-free scenarios; needs extra benign-only runs (new generation) |
| d | per scenario, every packet before the scenario's own attack start | **uses the label** | not acceptable for a detector comparison |

Until D15 is decided nothing is run with Kitsune on NSB-2P.

## Addendum 2026-11-30 (author decision): search on 15 of 19, smaller subset for the final run

- **Why.** With seven KitNETs per extractor pass, Kitsune ran at 75–117 packets/s per process (not the 2,566 packets/s
  of the pilot budget). On 2026-11-30, the seed-42 search had finished 15 of its 19 validation scenarios after 2.6 days.
  The two att1000 UDP scenarios still running (10.3 M and 4.0 M packets) would have needed about 6 and 10 more days.
  The larger one was killed at its 3 GB cap at 11:17 (the per-packet output was a Python list of lists).
- **Search.** The size is chosen on the 15 completed validation scenarios (`kitsune_method.py tune --cached-only`):
  seven sizes on split seed 42's validation units of those 15 scenarios, confirmed on each seed's validation units
  among the same 15 (2–4 scenarios for seeds 123–1024). The four missing scenarios are all main-part UDP; none is in
  the selection basis.
- **Final run.** The selected size only, masked input only, on a smaller subset drawn by the rule in
  `analysis/baselines/kitsune_subset_small.py` (eligibility ≤ 3.0 M expected gateway packets; seeded per-cell order;
  complete rounds within a 3-day budget at half the measured one-KitNET throughput). The rule was committed before any
  final fit ran. Its only measured input is the throughput profile. Output: `kitsune_subset_dev_small.csv` and its
  coverage table. Elements already computed by the search are reused for the selected size, after a check that a
  one-KitNET pass reproduces them. If Kitsune cannot finish within 3 days, it is dropped from the main comparison and
  the reason is recorded for the paper.
- **Drawn 2026-11-30** (`kitsune_subset_small.py --pps 444 --jobs 2`): 444 packets/s is the lower of two one-KitNET
  profiles (dev, not citable; `results/dev/2026-11-30_kitsune_profile`: 674 packets/s on a 0.21 M-packet low-load
  scenario, 444 packets/s and 524 MiB on a 1.02 M-packet att1000 SYN scenario, with the final lane running). The
  one-KitNET pass reproduced the cached size-10 elements bit for bit. Budget 115 M packets: all 4 rounds fit, **91 of
  96 scenarios**, 32.5 M expected packets. Not eligible (> 3.0 M): 5 main-part UDP scenarios (fifo100 att1000 ×1,
  fqcodel att1000 ×3, fqcodel att300 ×1), so the highest-volume UDP floods are not in Kitsune's evaluation. Every seed
  has validation and test scenarios in each part × attack kind (fewest: seed 456, validation main UDP, 1 scenario).
  Files: `kitsune_subset_dev_small.csv`, `kitsune_subset_dev_small_coverage.csv`. Lane: `analysis/lanes/exp17_kitsune_small.sh`
  (2 workers, 3G cap, nice 19, 72 h limit).
