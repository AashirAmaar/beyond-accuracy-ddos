# Spec: reimplementations of two baselines without released code (D34; written 2026-11-27, before their code)

Sources: Tsobdjou, Pierre, Quintero, "An Online Entropy-Based DDoS Flooding Attack Detection System With Dynamic
Threshold", IEEE TNSM 19(2), 2022 (§III.C, Algorithms 1–5,
Eqs. 2–5, §IV.C); Zhang et al., "Real-Time Malicious Traffic Detection With Online Isolation Forest Over SD-WAN",
IEEE TIFS 18, 2023 (§III.A–B, Algorithm 1, Eqs. 2–10, §IV.A).
"P:" = what the paper states; "Here:" = what this reimplementation does where NSB-2P or the protocol (CRITERIA.md,
EXP16 plan §2.10–2.11) forces a choice or the paper is silent. Both run on the gateway view, one scenario at a time,
online (causal), and use no label at evaluation time.

## 1. Entropy with dynamic threshold (Tsobdjou et al. 2022) — `analysis/baselines/entropy_tsobdjou.py`

| Step | P: paper | Here |
|---|---|---|
| Traffic | every packet through the switch in front of the servers | every IP datagram at the gateway (both directions), counted from the capture-point 100-ms counters (`*_gateway_bins100.parquet`: per directional 5-tuple and bin, packets per datagram, D16), summed over ports |
| Window | ΔT, 1–4 s | ΔT ∈ {0.1, 0.2} s (a multiple of the 100-ms counters; windows aligned to t = 0, so they nest in the 1-s units) |
| Connections (Alg. 1) | (src IP, dst IP) pair, direction of its first packet; F, B = packets forward / backward in the window | unordered IP pair per window; P_i = F + B = all packets between the two addresses in the window |
| Suspicion (Alg. 2, Eq. 2–3) | normalised Shannon entropy of the source IP over the window's packets, E = −Σ p log2 p / log2 \|A\|; suspicious if E < δ | same; E = 0 when \|A\| ≤ 1; a window without packets is skipped (no decision, no update) |
| Attack connections (Alg. 3) | in a suspicious window, connection with P_i > S | same |
| Threshold update (Alg. 5) | only after a non-suspicious window: push E and the mean packets per connection into the last-N vectors EV, PV; δ = M − kσ, S = R + jd | same; population SD |
| Initialisation (A2, Eq. 4–5) | first N windows assumed legitimate | the windows in [0, 2.0) s (the earliest possible attack start, the same for every scenario; no label, as D15), so N = 2.0 s / ΔT (20 at 0.1 s, as the paper's N = 20) |
| Parameters | N = 20; k 1–16, j 1–13; reported setting k = 12, j = 5 (ΔT = 4 s) | default (trial 0): ΔT 0.1 s, k 12, j 5; search (§2.10): ΔT {0.1, 0.2}, k {1..16}, j {1..13} |

**Score (needed for matched-recall operating points; the paper's detector is binary).** For connection c in window w,
s(c, w) = min((δ_w − E_w) / max(σ_w, 1e-9), (P_c,w − S_w) / max(d_w, 1e-9)), using the thresholds in force during w.
The paper's own decision (suspicious and P > S) is exactly s > 0; it is reported as the published operating point.
**Unit score** (plan §2.9): max of s over the windows w inside the unit's 1-s window k for the connection {host,
server}. Unsupervised: nothing is fit on the training groups; (ΔT, k, j) are chosen on the validation groups.

## 2. Online isolation forest, OADSD (Zhang et al. 2023) — `analysis/baselines/iforest_zhang.py`

| Step | P: paper | Here |
|---|---|---|
| Time slot µ | e.g. 10 s; detect per slot | µ = 1 s (the unit window; 10 s would span most of a 15-s scenario) |
| Flow | 5-tuple (src, dst, sport, dport, proto) | directional 5-tuple, as P; scored in every slot in which it sends toward the server |
| Flow vector (DDFE step 2) | L packets × M features per packet, zero-padded (L = 900 default); short flow: packets of the current slot; long flow: a sample of earlier slots' samples plus the current slot | the flow's most recent L = 900 packets up to the end of slot k (current and earlier slots; causal), zero-padded; P's sampling rule is unspecified |
| Packet features | M per packet, "e.g. packet size, payload size, packet head, payload" | raw: IP total length, transport payload length, header length (IP + transport), plus IAT (s since the flow's previous packet), direction 0, TCP flags, TCP window, TTL (the header fields Sec-CDAN uses). Masked (D16): the three length fields set to 0 and non-first IP fragments dropped. Captures hold headers only (no payload bytes) |
| Autoencoder (DDFE step 3) | 1D-CNN, average pooling in front (reduces the L × M input), skip connections (pre-activation ResNet), unsupervised MSE; encoder output = flow feature vector h | average pooling 9 → 100 × M; encoder: Conv1d(M, 32, 5) → [pre-activation residual block: BN-ReLU-Conv(32, 32, 3) × 2 + skip] → Conv1d stride 2 (64) → global average → Linear → code h (size 16); mirrored decoder; Adam 1e-3, batch 512, 5 epochs, MSE; inputs log1p + standardised (training statistics); fit on a sample of ≤ 200,000 flow-windows of the training groups (≤ 200 per scenario, seed 42) |
| Isolation forest (§III.B.1) | random subsample Y of H; random feature; split uniform in (min, max); grow until every leaf holds one sample; T trees | same (own numpy implementation, unbounded depth); defaults T = 100, ψ = 256 (P gives neither; these are Liu et al.'s defaults) |
| Score (Alg. 1, Eq. 2) | visited-internal-node vector Z_A; malicious if w · Z_A > λ, λ = 0.6, initial w = 1 | path length h_w(A) = w · Z_A / T; score s(A) = 2^(−h_w(A) / c(ψ)) (the standard iForest score when w = 1, where λ = 0.6 is meaningful); malicious if s > λ |
| On-demand update (§III.B.2, Eqs. 8–10) | when observed FPR − target FPR (10%) ≥ trigger (5%), operator feedback ŷ on arriving flows updates w by online mirror descent: w ← w − (η_t / δ) Σ ∇f_i, ∇f = −ŷ Z if misclassified; η_t = G / √t; G = 1 (max weight); δ = 2 | the same rule on the path-length form (∇ = −ŷ Z / T on h_w with ŷ = +1 benign, −1 attack), weights clipped to [−G, G]; feedback = training labels, streamed over the training groups' flow-windows in batches of 1,000 (seeded order); **frozen before validation and evaluation** (no label is used on evaluation data) |
| Training data | 80% of traffic (benign and attack) | the training groups (benign and attack) |

**Unit score** (plan §2.9): max of s over the host's flow-windows toward the server in window k. Variants: raw and
masked input (D16), both reported; the configuration is searched on the masked input and reused for raw.
**Search** (§2.10): trial 0 = defaults above; space T {50, 100, 200}, ψ {64, 256, 1024}, code size {8, 16, 32},
δ {1, 2, 4}, update on / off.

## 3. What is not reproduced
- Entropy: the paper's GNS3 test bed, httperf / hping3 traffic and alert module (Alg. 4) — only the detector.
- OADSD: the SD-WAN controller, edge-device distribution, certificates, rollback and the operator-in-the-loop timing;
  the paper's unspecified autoencoder sizes and long-flow sampling rule are replaced by the choices above. The paper
  reports AUC / AP; here the unit metrics of the protocol apply.
