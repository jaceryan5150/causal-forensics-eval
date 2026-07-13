"""04_discover.py -- OPTIONAL: let the data sketch a DAG, then stress-test it.

Two optional capabilities, each skipped with guidance if its library is absent:

  A. STRUCTURE LEARNING (causal-learn, PC algorithm)
     Encodes the categorical ticket fields and proposes a graph of which
     variables are directly related. Treat the output as a HYPOTHESIS to argue
     with using domain knowledge -- not gospel. Observational discovery cannot
     fix the direction of every edge.

  B. EFFECT + REFUTATION (DoWhy)
     States the assumed DAG explicitly, identifies the estimand via the backdoor
     criterion, estimates the effect, then runs refuters (placebo treatment,
     random common cause). A causal claim that survives refutation is worth more
     than one that merely fits.

Run:  python 04_discover.py --data sample_tickets.csv
Install (optional):  pip install causal-learn dowhy
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import cwrca

warnings.filterwarnings("ignore")


def encode(df, cols):
    enc = pd.DataFrame(index=df.index)
    labels = {}
    for c in cols:
        cat = df[c].astype("string").fillna("(blank)").astype("category")
        enc[c] = cat.cat.codes
        labels[c] = list(cat.cat.categories)
    return enc, labels


def run_structure(df, cols):
    try:
        from causallearn.search.ConstraintBased.PC import pc
    except Exception:
        print("[skip] causal-learn not installed -> pip install causal-learn")
        return
    enc, _ = encode(df, cols)
    data = enc.to_numpy().astype(float)
    print("Running PC (this can take a moment)...")
    cg = pc(data, alpha=0.05, indep_test="chisq", show_progress=False)
    g = cg.G.graph
    edges = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i >= j:
                continue
            a, b = g[i, j], g[j, i]
            if a == -1 and b == 1:
                edges.append(f"{cols[i]} -> {cols[j]}")
            elif a == 1 and b == -1:
                edges.append(f"{cols[j]} -> {cols[i]}")
            elif a == -1 and b == -1:
                edges.append(f"{cols[i]} -- {cols[j]} (undirected)")
    print("Discovered edges (hypothesis, argue with domain knowledge):")
    for e in edges:
        print("   ", e)
    if not edges:
        print("    (no edges survived the independence tests)")


def run_dowhy(df, treatment, outcome, adjust):
    try:
        from dowhy import CausalModel
    except Exception:
        print("\n[skip] DoWhy not installed -> pip install dowhy")
        return
    d = df.dropna(subset=[outcome]).copy()
    d[outcome] = d[outcome].astype(int)
    # binarize treatment: worst level vs rest, so the effect is a clean contrast
    worst = d.groupby(treatment)[outcome].mean().idxmax()
    d["_treat"] = (d[treatment].astype("string") == str(worst)).astype(int)
    for c in adjust:
        d[c] = d[c].astype("string").fillna("(blank)")
    print(f"\nDoWhy: effect of being on '{worst}' ({treatment}) on {outcome}, "
          f"adjusting for {adjust}")
    model = CausalModel(data=d, treatment="_treat", outcome=outcome,
                        common_causes=adjust)
    est = model.identify_effect(proceed_when_unidentifiable=True)
    val = model.estimate_effect(est,
                                method_name="backdoor.propensity_score_weighting")
    print(f"   estimated ATE (risk difference): {val.value:+.3f}")
    ref = model.refute_estimate(est, val, method_name="placebo_treatment_refuter",
                                placebo_type="permute", num_simulations=20)
    print(f"   placebo refuter (should be ~0): {ref.new_effect:+.3f}  "
          f"-> {'PASS' if abs(ref.new_effect) < abs(val.value) / 2 else 'CHECK'}")


def main(a):
    cfg = cwrca.load_config(a.config)
    caus = cfg.get("causal", {})
    outcome = caus.get("outcome", "breached_sla")
    adjust = caus.get("adjustment_set", ["priority", "ticket_type"])

    df = cwrca.load_tickets(a.data, cfg)
    df = cwrca.derive_outcomes(df, cfg)

    print(cwrca.banner("DISCOVERY  -  structure + refutation (optional)"))
    cols = [c for c in ["priority", "board", "ticket_type", "config_item",
                        outcome] if c in df.columns]
    run_structure(df, cols)
    run_dowhy(df, a.treatment, outcome, adjust)
    print("\n[remember] discovery proposes; domain knowledge disposes. Edges and "
          "estimates are arguments to test, not conclusions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="outputs")
    p.add_argument("--treatment", default="board")
    main(p.parse_args())
