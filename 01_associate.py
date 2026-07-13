"""01_associate.py -- RUNG 1: ASSOCIATION ("seeing").

The descriptive layer. What co-occurs with bad outcomes? This is where most RCA
reporting begins AND ends -- useful for spotting where to look, but it cannot
tell cause from confounding. Outputs:

  * Pareto tables  (which few clients / items / CIs / techs drive the volume)
  * Chronic repeats (same problem recurring -> the everyday meaning of root cause)
  * Lift table     (breach rate per attribute value vs the base rate)
  * Cramer's V     (strength of association between each attribute and breach)

Run:  python 01_associate.py --data sample_tickets.csv
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import cwrca


def pareto(df, col, outdir, top=12):
    g = (df.groupby(col).size().sort_values(ascending=False).rename("tickets")
         .to_frame())
    g["pct"] = 100 * g["tickets"] / g["tickets"].sum()
    g["cum_pct"] = g["pct"].cumsum()
    g.head(top).to_csv(f"{outdir}/pareto_{col}.csv")
    return g.head(top)


def cramers_v(df, col, outcome="breached_sla"):
    tab = pd.crosstab(df[col], df[outcome])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    chi2 = chi2_contingency(tab)[0]
    n = tab.to_numpy().sum()
    r, k = tab.shape
    phi2 = chi2 / n
    return float(np.sqrt(phi2 / max(1e-9, min(k - 1, r - 1))))


def lift_table(df, cols, outcome="breached_sla", min_n=25):
    base = df[outcome].mean()
    out = []
    for col in cols:
        grp = df.groupby(col)[outcome].agg(["mean", "size"])
        for val, row in grp.iterrows():
            if row["size"] < min_n:
                continue
            out.append({
                "attribute": col, "value": str(val), "n": int(row["size"]),
                "breach_rate": round(float(row["mean"]), 3),
                "lift_vs_base": round(float(row["mean"] / base), 2) if base else np.nan,
            })
    res = pd.DataFrame(out).sort_values("lift_vs_base", ascending=False)
    return base, res


def main(a):
    cfg = cwrca.load_config(a.config)
    out = cwrca.ensure_outdir(a.out)
    df = cwrca.load_tickets(a.data, cfg)
    df = cwrca.derive_outcomes(df, cfg)
    df = cwrca.detect_repeats(df, cfg)

    print(cwrca.banner("RUNG 1  -  ASSOCIATION"))
    print(f"tickets={len(df)}  base breach rate={df['breached_sla'].mean():.1%}  "
          f"repeat rate={df['is_repeat'].mean():.1%}  "
          f"reopen rate={df['reopened'].mean():.1%}")

    # --- Pareto: where does the volume concentrate? ----------------------- #
    print("\nPareto - top configuration items by ticket volume:")
    print(pareto(df, "config_item", out).to_string())
    for col in ["company", "item", "board", "tech"]:
        pareto(df, col, out)

    # --- Chronic repeats: strongest plain-language RCA signal ------------- #
    chronic = (df[df["is_repeat"]]
               .groupby("repeat_group")
               .agg(repeats=("is_repeat", "size"),
                    breach_rate=("breached_sla", "mean"),
                    reopen_rate=("reopened", "mean"))
               .sort_values("repeats", ascending=False))
    chronic.to_csv(f"{out}/chronic_repeats.csv")
    print("\nChronic problems (recurring within window) - top 10:")
    print(chronic.head(10).round(3).to_string())

    # --- Lift + association strength -------------------------------------- #
    cols = ["priority", "board", "ticket_type", "item", "config_item",
            "tech", "company"]
    base, lift = lift_table(df, cols)
    lift.to_csv(f"{out}/lift_table.csv", index=False)
    print(f"\nLift table (breach base rate = {base:.1%}) - top 12 by lift:")
    print(lift.head(12).to_string(index=False))

    cv = pd.Series({c: cramers_v(df, c) for c in cols}, name="cramers_v") \
        .sort_values(ascending=False).round(3)
    cv.to_csv(f"{out}/association_strength.csv")
    print("\nAssociation strength with breach (Cramer's V, 0-1):")
    print(cv.to_string())

    print("\n[caveat] Rung 1 cannot separate cause from confounding. A high-lift "
          "tech may simply be handed the hard tickets. Proceed to 02_intervene.py.")
    df.to_parquet(f"{out}/_prepared.parquet") if _has_parquet() else \
        df.to_csv(f"{out}/_prepared.csv", index=False)


def _has_parquet():
    try:
        import pyarrow  # noqa
        return True
    except Exception:
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="outputs")
    main(p.parse_args())
