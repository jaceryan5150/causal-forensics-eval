"""02_intervene.py -- RUNG 2: INTERVENTION ("doing").

Estimates the effect of a treatment (board / tech / CI) on breach AFTER blocking
confounding via the backdoor adjustment set in config (priority, ticket_type).

Two complementary estimators, on purpose:
  A. Direct standardization / g-formula  -- transparent, non-parametric:
        adjusted_rate(t) = sum_z  P(breach | T=t, Z=z) * P(Z=z)
     i.e. "what would each board's breach rate be if every board saw the SAME
     mix of priorities/types as the company overall." This is do(T=t).
  B. Logistic regression odds ratios     -- parametric, gives CIs.

The headline test: a treatment whose RAW rate is high but whose ADJUSTED rate
falls back to baseline was never causal -- it was confounded (Simpson's paradox).

Run:  python 02_intervene.py --data sample_tickets.csv --treatment tech
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import cwrca

warnings.filterwarnings("ignore")


def standardize(df, treatment, adjust, outcome="breached_sla", min_n=20):
    """g-formula: marginal-standardized outcome rate per treatment level."""
    df = df.dropna(subset=[outcome]).copy()
    # stratum weights from the WHOLE population P(Z)
    strata = df.groupby(adjust).size().rename("w")
    weights = (strata / strata.sum()).reset_index()

    rows = []
    raw = df.groupby(treatment)[outcome].mean()
    counts = df.groupby(treatment).size()
    # conditional rate P(Y | T=t, Z=z) with shrinkage toward the level's own mean
    cond = (df.groupby([treatment] + adjust)[outcome]
            .mean().reset_index().rename(columns={outcome: "p"}))
    for t in df[treatment].dropna().unique():
        if counts.get(t, 0) < min_n:
            continue
        ct = cond[cond[treatment] == t].merge(weights, on=adjust, how="right")
        # if a (t,z) cell is missing, fall back to that treatment's raw rate
        ct["p"] = ct["p"].fillna(raw.get(t, df[outcome].mean()))
        adj = float((ct["p"] * ct["w"]).sum() / ct["w"].sum())
        rows.append({"level": str(t), "n": int(counts[t]),
                     "raw_rate": round(float(raw[t]), 3),
                     "adjusted_rate": round(adj, 3),
                     "raw_minus_adj": round(float(raw[t]) - adj, 3)})
    res = pd.DataFrame(rows).sort_values("adjusted_rate", ascending=False)
    res["base_rate"] = round(df[outcome].mean(), 3)
    return res


def logit_odds_ratios(df, treatment, adjust, outcome="breached_sla"):
    import statsmodels.formula.api as smf
    d = df.dropna(subset=[outcome]).copy()
    d["_y"] = d[outcome].astype(int)
    for c in [treatment] + adjust:
        d[c] = d[c].astype("string").fillna("(blank)")
    rhs = " + ".join([f"C(Q('{treatment}'))"] + [f"C(Q('{c}'))" for c in adjust])
    try:
        m = smf.logit(f"_y ~ {rhs}", data=d).fit(disp=False, maxiter=200)
    except Exception as e:
        return pd.DataFrame({"note": [f"logit did not converge: {e}"]})
    params = m.params
    conf = m.conf_int()
    tag = f"C(Q('{treatment}'))"
    rows = []
    for name in params.index:
        if not name.startswith(tag):
            continue
        lvl = name.split("[T.")[-1].rstrip("]")
        rows.append({"level_vs_ref": lvl,
                     "odds_ratio": round(float(np.exp(params[name])), 2),
                     "ci_low": round(float(np.exp(conf.loc[name, 0])), 2),
                     "ci_high": round(float(np.exp(conf.loc[name, 1])), 2),
                     "p_value": round(float(m.pvalues[name]), 4)})
    return pd.DataFrame(rows).sort_values("odds_ratio", ascending=False)


def main(a):
    cfg = cwrca.load_config(a.config)
    out = cwrca.ensure_outdir(a.out)
    caus = cfg.get("causal", {})
    outcome = caus.get("outcome", "breached_sla")
    adjust = [c for c in caus.get("adjustment_set", ["priority", "ticket_type"])]
    treatments = [a.treatment] if a.treatment else caus.get("treatments", ["board", "tech"])

    df = cwrca.load_tickets(a.data, cfg)
    df = cwrca.derive_outcomes(df, cfg)

    print(cwrca.banner("RUNG 2  -  INTERVENTION  (backdoor-adjusted)"))
    print(f"outcome={outcome}   adjustment set (blocks backdoor) = {adjust}")

    for t in treatments:
        if t not in df.columns:
            continue
        print(cwrca.banner(f"treatment: {t}"))
        std = standardize(df, t, adjust, outcome)
        std.to_csv(f"{out}/intervene_{t}_standardized.csv", index=False)
        print("g-formula standardization  (raw vs do(T=level)):")
        print(std.to_string(index=False))

        flips = std[std["raw_minus_adj"].abs() >= 0.06]
        for _, r in flips.iterrows():
            verdict = ("CONFOUNDED: raw rate inflated by case-mix; adjusted "
                       "falls toward base") if r["raw_minus_adj"] > 0 else \
                      ("MASKED: looks fine raw but is worse once case-mix "
                       "is accounted for")
            print(f"  -> {r['level']}: {verdict} "
                  f"(raw {r['raw_rate']:.0%} vs adj {r['adjusted_rate']:.0%}).")

        orr = logit_odds_ratios(df, t, adjust, outcome)
        orr.to_csv(f"{out}/intervene_{t}_oddsratios.csv", index=False)
        print("\nlogistic odds ratios vs reference level (adjusted):")
        print(orr.to_string(index=False))

    print("\n[read it like this] After adjustment, an OR near 1.0 with raw lift "
          "above 1 = confounding, not cause. An OR that stays well above 1 = a "
          "genuine causal lever. Then ask 'what would have happened?' in "
          "03_counterfactual.py.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="outputs")
    p.add_argument("--treatment", default=None,
                   help="board | tech | config_item ; default = all in config")
    main(p.parse_args())
