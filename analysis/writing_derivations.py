"""EXP13: derived quantities the manuscript prints, from gated runs and the built v2 dataset (writing session 2026-11-23).

No model is fitted and no simulation is run. Every output is a mean or SD over seeds, a unit conversion, or a count.

benign_udp_alarms.csv
    Benign-UDP false positive rate per model (mean, SD over the five split seeds) and its conversion to false alarms per
    benign UDP flow-hour, A_h = FPR x 3600 (one flow-window record = one flow observed for 1 s; manuscript Eq. alarms).
    Sources: EXP12 S4wnb (both label variants, per record), EXP09a no-byte S4nb/S4wnb (both label variants; pooled fit,
    configuration split, all records), and the released grid of review_2026-11-09 (versions original/balanced,
    configuration split, S1-S4). Columns: source, run, data, labels, setting, split, model, n_seeds, fpr_benign_udp_mean,
    fpr_benign_udp_sd, alarms_per_benign_udp_flow_hour_mean, alarms_per_benign_udp_flow_hour_sd, fpr_mean, fpr_sd.
syn_flood_summary.csv
    Per attack kind and number of attackers (v2 scenarios.csv): scenarios, legitimate and attack SYNs accepted and
    refused by the server's half-open backlog (sums and per-scenario medians), the share of legitimate SYNs refused
    (sum refused / sum offered), scenarios whose half-open table reached the backlog, Poisson transfers started.
attack_window_v2.csv
    The distinct (seed, attack_start, attack_stop, duration) of v2 and the number of scenarios with each.
"""
import argparse, hashlib, os
import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
V2_SCENARIOS = os.path.join(os.path.dirname(R), "data", "v2", "scenarios.csv")
EXP12 = {"original": "2026-11-20_EXP12_transformer_v2_S4wnb", "active": "2026-11-20_EXP12_transformer_v2_S4wnb_active"}
EXP09A = {"original": "2026-11-20_EXP09a_v2_nobytes", "active": "2026-11-20_EXP09a_v2_nobytes_active"}
RELEASED = "review_2026-11-09"
SECONDS_PER_HOUR = 3600


def agg(d, keys, fpr_col, fpr_all_col):
    g = d.groupby(keys)
    out = pd.DataFrame({
        "n_seeds": g.seed.nunique(),
        "fpr_benign_udp_mean": g[fpr_col].mean(), "fpr_benign_udp_sd": g[fpr_col].std(ddof=1),
        "fpr_mean": g[fpr_all_col].mean(), "fpr_sd": g[fpr_all_col].std(ddof=1)}).reset_index()
    out["alarms_per_benign_udp_flow_hour_mean"] = out.fpr_benign_udp_mean * SECONDS_PER_HOUR
    out["alarms_per_benign_udp_flow_hour_sd"] = out.fpr_benign_udp_sd * SECONDS_PER_HOUR
    return out


def alarms():
    rows = []
    for lab, run in EXP12.items():
        d = pd.read_csv(os.path.join(R, run, "results.csv"))
        d = d[d.unit == "record"]
        a = agg(d, ["model", "features"], "fpr_benign_udp", "fpr").rename(columns={"features": "setting"})
        a = a.assign(source="EXP12", run=run, data="v2", labels=lab, split="config (flows)")
        rows.append(a)
    for lab, run in EXP09A.items():
        d = pd.read_csv(os.path.join(R, run, "grid.csv"))
        d = d[(d.pooling == "pooled") & (d.protocol == "config") & (d["eval"] == "all")]
        a = agg(d, ["model", "setting"], "fpr_benign_udp", "fpr").assign(
            source="EXP09a", run=run, data="v2", labels=lab, split="config")
        rows.append(a)
    d = pd.read_csv(os.path.join(R, RELEASED, "grid", "grid.csv"))
    d = d[d.protocol == "config"]
    a = agg(d, ["version", "model", "setting"], "fpr_udp", "fpr").rename(columns={"version": "data"}).assign(
        source="released grid", run=RELEASED, labels="original", split="config")
    rows.append(a)
    cols = ["source", "run", "data", "labels", "setting", "split", "model", "n_seeds", "fpr_benign_udp_mean",
            "fpr_benign_udp_sd", "alarms_per_benign_udp_flow_hour_mean", "alarms_per_benign_udp_flow_hour_sd",
            "fpr_mean", "fpr_sd"]
    return pd.concat(rows)[cols]


def syn_summary(s):
    s = s.assign(offered_legit=s.syn_accepted_legit + s.syn_refused_legit,
                 backlog_full=(s.max_half_open >= s.backlog).astype(int))
    g = s.groupby(["attack_kind", "n_attackers"])
    out = pd.DataFrame({
        "scenarios": g.size(),
        "syn_accepted_legit_sum": g.syn_accepted_legit.sum(), "syn_refused_legit_sum": g.syn_refused_legit.sum(),
        "syn_refused_legit_median": g.syn_refused_legit.median(),
        "syn_accepted_attack_sum": g.syn_accepted_attack.sum(), "syn_refused_attack_sum": g.syn_refused_attack.sum(),
        "syn_refused_attack_median": g.syn_refused_attack.median(),
        "scenarios_backlog_full": g.backlog_full.sum(), "max_half_open_max": g.max_half_open.max(),
        "n_transfers_median": g.n_transfers.median()}).reset_index()
    out["legit_refused_share"] = out.syn_refused_legit_sum / (out.syn_accepted_legit_sum + out.syn_refused_legit_sum)
    tot = pd.DataFrame([{
        "attack_kind": k, "n_attackers": "all", "scenarios": len(x),
        "syn_accepted_legit_sum": x.syn_accepted_legit.sum(), "syn_refused_legit_sum": x.syn_refused_legit.sum(),
        "syn_refused_legit_median": x.syn_refused_legit.median(),
        "syn_accepted_attack_sum": x.syn_accepted_attack.sum(), "syn_refused_attack_sum": x.syn_refused_attack.sum(),
        "syn_refused_attack_median": x.syn_refused_attack.median(),
        "scenarios_backlog_full": x.backlog_full.sum(), "max_half_open_max": x.max_half_open.max(),
        "n_transfers_median": x.n_transfers.median(),
        "legit_refused_share": x.syn_refused_legit.sum() / x.offered_legit.sum()} for k, x in s.groupby("attack_kind")])
    return pd.concat([out, tot])


def attack_window(s):
    w = s.assign(duration=(s.attack_stop - s.attack_start).round(5))
    return w.groupby(["seed", "attack_start", "attack_stop", "duration"]).size().rename("scenarios").reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    al = alarms()
    al.to_csv(os.path.join(a.out, "benign_udp_alarms.csv"), index=False)
    s = pd.read_csv(V2_SCENARIOS)
    sha = hashlib.sha256(open(V2_SCENARIOS, "rb").read()).hexdigest()
    syn_summary(s).to_csv(os.path.join(a.out, "syn_flood_summary.csv"), index=False)
    attack_window(s).to_csv(os.path.join(a.out, "attack_window_v2.csv"), index=False)
    with open(os.path.join(a.out, "inputs.txt"), "w") as f:
        f.write(f"data/v2/scenarios.csv sha256 {sha}\n")
        for run in [*EXP12.values(), *EXP09A.values(), RELEASED]:
            f.write(f"results/{run}\n")
    pd.set_option("display.width", 200)
    print(al[al.data == "v2"].round(4).to_string(index=False))
    print(syn_summary(s).to_string(index=False))
    print(attack_window(s).to_string(index=False))


if __name__ == "__main__":
    main()
