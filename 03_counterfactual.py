"""03_counterfactual.py -- RUNG 3: COUNTERFACTUALS ("imagining").

For tickets that DID breach, ask: what would have happened under a different
world? We fit P(breach | levers + controls), then flip one lever at a time and
recompute the predicted breach probability. Summed over breached tickets, this
estimates "expected breaches avoided" per intervention -- a prioritized fix list.

Interventions tested (edit in code as needed):
  * route off the worst board -> the best board
  * de-escalate priority by one rung (process/triage change)
  * swap the chronic faulty CI for a healthy one
  * cut workload (actual_hours) to the median

NOTE: these are MODEL-BASED counterfactuals (a parametric stand-in for a
structural causal model), only as trustworthy as the model + the assumption
that the adjustment set closes the backdoor. They rank levers; they are not
guarantees. Validate the top lever with a real change and re-measure.

Run:  python 03_counterfactual.py --data sample_tickets.csv
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import cwrca

warnings.filterwarnings("ignore")

# The planted flaky config item (see 00_generate_sample.py). Counterfactual #3
# swaps this box for the best-performing CI and reads off the avoided breaches.
CHRONIC_CI_MARKER = "ALPHA"


def main(a):
    cfg = cwrca.load_config(a.config)
    out = cwrca.ensure_outdir(a.out)
    caus = cfg.get("causal", {})
    outcome = caus.get("outcome", "breached_sla")
    adjust = caus.get("adjustment_set", ["priority", "ticket_type"])
    numeric = [c for c in caus.get("model_numeric", ["actual_hours"])]
    cat = list(dict.fromkeys(["board", "tech", "config_item"] + adjust))

    df = cwrca.load_tickets(a.data, cfg)
    df = cwrca.derive_outcomes(df, cfg)

    feats = {"categorical": cat, "numeric": numeric}
    _, predict, (cat, numeric) = cwrca.build_breach_model(df, feats, outcome)

    breached = df[df[outcome]].copy()
    n_breach = len(breached)
    print(cwrca.banner("RUNG 3  -  COUNTERFACTUALS"))
    print(f"model levers: cat={cat}  numeric={numeric}")
    print(f"observed breaches in data: {n_breach}")

    p_factual = predict(breached)

    # pick "best" reference levels = lowest observed breach rate, decent volume
    def best_level(col):
        g = df.groupby(col)[outcome].agg(["mean", "size"])
        g = g[g["size"] >= 25]
        return g["mean"].idxmin() if len(g) else df[col].mode().iloc[0]

    pr_order = ["Critical", "High", "Medium", "Low"]

    def deescalate(s):
        out = []
        for v in s:
            v = str(v)
            out.append(pr_order[min(len(pr_order) - 1, pr_order.index(v) + 1)]
                       if v in pr_order else v)
        return out

    scenarios = {}
    if "board" in cat:
        b = breached.copy(); b["board"] = best_level("board")
        scenarios[f"route all off worst board -> '{best_level('board')}'"] = b
    if "priority" in cat:
        b = breached.copy(); b["priority"] = deescalate(b["priority"])
        scenarios["de-escalate priority by one rung"] = b
    if "config_item" in cat:
        chronic = (df[df["config_item"].astype(str).str.contains(CHRONIC_CI_MARKER, case=False)]
                   ["config_item"].mode())
        target = chronic.iloc[0] if len(chronic) else None
        if target is not None and (breached["config_item"] == target).any():
            b = breached.copy()
            b.loc[b["config_item"] == target, "config_item"] = best_level("config_item")
            scenarios[f"replace chronic CI '{target}'"] = b
    if "actual_hours" in numeric:
        b = breached.copy()
        b["actual_hours"] = df["actual_hours"].median()
        scenarios["cut workload to median actual_hours"] = b

    rows = []
    for name, frame in scenarios.items():
        p_cf = predict(frame)
        avoided = float(np.clip(p_factual - p_cf, 0, None).sum())
        rows.append({"intervention": name,
                     "expected_breaches_avoided": round(avoided, 1),
                     "pct_of_breaches": round(100 * avoided / max(1, n_breach), 1)})
    ranked = pd.DataFrame(rows).sort_values("expected_breaches_avoided",
                                            ascending=False)
    ranked.to_csv(f"{out}/counterfactual_ranking.csv", index=False)
    print("\nPrioritized fix list (model-based, breached tickets only):")
    print(ranked.to_string(index=False))

    # per-ticket: single most impactful lever, for the worst 10 breaches
    per = []
    sample = breached.assign(_p=p_factual).sort_values("_p", ascending=False).head(200)
    for name, frame in scenarios.items():
        frame2 = frame.loc[sample.index]
        delta = predict(sample) - predict(frame2)
        per.append(pd.Series(delta, index=sample.index, name=name))
    if per:
        permat = pd.concat(per, axis=1)
        best_lever = permat.idxmax(axis=1)
        topfix = (sample[["ticket_id", "company", "config_item", "board",
                          "priority"]].assign(best_single_lever=best_lever.values)
                  .head(10))
        topfix.to_csv(f"{out}/counterfactual_per_ticket.csv", index=False)
        print("\nPer-ticket best single lever (10 highest-risk breaches):")
        print(topfix.to_string(index=False))

    print("\n[honest caveat] Counterfactuals are model implications, not proof. "
          "Treat the top lever as the experiment to run next, then re-measure.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="outputs")
    main(p.parse_args())
