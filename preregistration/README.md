# Success criteria of CARD: every committed version

CARD's success criteria (C1–C5) were written before any CARD model was trained and amended three times before the
single evaluation on the sealed test set. These are the four committed versions of `experiments/nsb2p/CRITERIA.md`,
taken from the private development history unchanged. The sealed scenarios could only be read with the SHA-256 of the
current criteria file as key (`analysis/sealed_guard.py`), so each amendment changed the key.

| File | Commit | Committed (UTC+8) | SHA-256 | What |
|---|---|---|---|---|
| `CRITERIA_92b708a.md` | `92b708a` | 2026-11-25 12:59 | `0262864407f5f05f7e8e9cd9e566c04f532bd18d472c7fb9cdde9c843ab123d4` | criteria fixed, before any CARD model |
| `CRITERIA_a38b2df.md` | `a38b2df` | 2026-11-27 12:08 | `6733f66b6e579974bd43c241c97cea065ef00aaf3e9171f7fa5db10d293ce0df` | amendment 1 |
| `CRITERIA_0d416e8.md` | `0d416e8` | 2026-12-01 14:31 | `76b0ac07e039b4daeea484a1fb06ff0296166ecd03dc00a5fec9ac24636a55ec` | amendment 2 |
| `CRITERIA_bb8999a.md` | `bb8999a` | 2026-12-01 15:02 | `008d595cbc10f21ecc1991968d26b7d68380fb9e4bc28fcc8c5d8d1519b3a90b` | amendment 3, final (= `experiments/nsb2p/CRITERIA.md`) |

The sealed set was first read at 2026-12-01 20:25 (UTC+8), after amendment 3. Each amendment's date, old and new wording,
reason and the results seen before it are in the amendment table of the supplementary material. References in these files to
`memory/decisions.md` point to the private decision log of the development repository.
