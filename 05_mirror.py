"""05_mirror.py -- ORG-WIDE UNIFORM-LENS MIRROR (fairness gate before the ladder).

The most common way a forensic finding is *true but unfair* is that you only
pointed the lens at one subject. So the mirror computes the SAME scorecard for
every major entity -- nobody gets a custom metric, nobody is graded on a curve.

Its headline concentration metric is a Herfindahl-Hirschman Index (HHI) over each
company's per-technician hour share:

    HHI = sum_tech ( tech_hours / total_hours )^2

HHI near 0  = work spread across many hands.
HHI near 1  = one person carries everything.

The point is retraction: an entity that "feels too concentrated" is benchmarked
against its peers instead of against intuition. On the synthetic fixture the
flagged subject (Acme Mfg) lands BELOW the org median, so the over-concentration
headline is retracted the moment the same lens hits everyone.

Runs on the synthetic sample_tickets.csv only -- no real client data, no billing,
region, or member metadata. Pure concentration math over hours-per-tech-per-company.

Run:  python 05_mirror.py --data sample_tickets.csv --subject "Acme Mfg"
"""
import argparse
import numpy as np
import pandas as pd
import cwrca


def company_scorecard(subset: pd.DataFrame) -> dict:
    """Concentration + workload scorecard for one company's tickets."""
    n = len(subset)
    hours = pd.to_numeric(subset["actual_hours"], errors="coerce").fillna(0.0)
    total_hours = float(hours.sum())

    tech_hours = subset.assign(_h=hours).groupby("tech")["_h"].sum()
    tech_hours = tech_hours[tech_hours > 0]
    shares = (tech_hours / total_hours) if total_hours > 0 else tech_hours * 0.0

    hhi = float((shares ** 2).sum()) if total_hours > 0 else 0.0
    top_tech = str(tech_hours.idxmax()) if len(tech_hours) else "(none)"
    top_tech_pct = float(shares.max() * 100) if len(shares) else 0.0

    return {
        "entries": int(n),
        "total_hours": round(total_hours, 1),
        "n_techs": int(subset["tech"].nunique()),
        "top_tech": top_tech,
        "top_tech_pct": round(top_tech_pct, 1),
        "hhi": round(hhi, 4),
        "mean_entry_hrs": round(float(hours.mean()), 3) if n else 0.0,
        "tickets_per_tech": round(n / max(1, subset["tech"].nunique()), 1),
    }


def main(a):
    cfg = cwrca.load_config(a.config)
    out = cwrca.ensure_outdir(a.out)
    df = cwrca.load_tickets(a.data, cfg)

    print(cwrca.banner("ORG-WIDE MIRROR  -  every entity, one lens (HHI)"))
    print(f"tickets={len(df)}  companies={df['company'].nunique()}  "
          f"techs={df['tech'].nunique()}  min entries to qualify={a.min_entries}")

    counts = df.groupby("company").size()
    major = [c for c in counts.index if counts[c] >= a.min_entries]

    cards = []
    for company in major:
        card = {"company": str(company)}
        card.update(company_scorecard(df[df["company"] == company]))
        cards.append(card)

    board = (pd.DataFrame(cards)
             .sort_values("total_hours", ascending=False)
             .reset_index(drop=True))
    board.to_csv(f"{out}/mirror_scorecards.csv", index=False)

    print("\nScorecard (same metrics for everyone):")
    print(board[["company", "entries", "total_hours", "n_techs",
                 "top_tech", "top_tech_pct", "hhi",
                 "tickets_per_tech"]].to_string(index=False))

    hhi_mean = float(board["hhi"].mean())
    hhi_median = float(board["hhi"].median())
    print(cwrca.banner("ORG-WIDE HHI BENCHMARK"))
    print(f"HHI across {len(board)} major entities:  "
          f"mean={hhi_mean:.4f}   median={hhi_median:.4f}   "
          f"min={board['hhi'].min():.4f}   max={board['hhi'].max():.4f}")

    # --- The retraction: benchmark the flagged subject against its peers ---- #
    subj = board[board["company"] == a.subject]
    if len(subj):
        s = float(subj["hhi"].iloc[0])
        delta = s - hhi_median
        rank = int((board["hhi"] < s).sum()) + 1  # 1 = least concentrated
        if s < hhi_median:
            verdict = (f"RETRACTED: '{a.subject}' HHI {s:.4f} is BELOW the org "
                       f"median {hhi_median:.4f} ({delta:+.4f}) -- it is LESS "
                       "concentrated than the typical entity. The "
                       "'over-concentrated client' headline inverts under the "
                       "uniform lens.")
        else:
            verdict = (f"'{a.subject}' HHI {s:.4f} is at/above the org median "
                       f"{hhi_median:.4f} ({delta:+.4f}) -- concentration claim "
                       "is NOT retracted by the mirror; take it to the ladder.")
        print(cwrca.banner(f"MIRROR VERDICT  -  subject: {a.subject}"))
        print(f"  {a.subject}: HHI {s:.4f}, rank {rank}/{len(board)} "
              f"(1 = least concentrated).")
        print(f"  -> {verdict}")
    else:
        print(f"\n[note] subject '{a.subject}' not among major entities "
              f"(>= {a.min_entries} tickets); nothing to benchmark.")

    # --- markdown artifact -------------------------------------------------- #
    lines = ["# Org-Wide Mirror -- Every Entity, Same Lens\n",
             f"_Synthetic fixture ({len(df)} tickets, {len(board)} major "
             f"entities). Concentration = HHI over per-tech hour share._\n",
             f"**Org HHI benchmark:** mean {hhi_mean:.4f}, median {hhi_median:.4f}.\n",
             "| Company | Entries | Hours | Techs | Top Tech | Top % | HHI | Tickets/Tech |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in board.iterrows():
        lines.append(f"| {r['company']} | {r['entries']} | {r['total_hours']:.0f} | "
                     f"{r['n_techs']} | {r['top_tech']} | {r['top_tech_pct']:.1f}% | "
                     f"{r['hhi']:.4f} | {r['tickets_per_tech']} |")
    if len(subj):
        lines.append(f"\n**Verdict on {a.subject}:** {verdict}\n")
    lines.append("\n_This is the mirror. Every entity gets the same lens; "
                 "no one is benchmarked against intuition alone._\n")
    with open(f"{out}/mirror_report.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\nWrote {out}/mirror_scorecards.csv and {out}/mirror_report.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="outputs")
    p.add_argument("--subject", default="Acme Mfg",
                   help="entity to benchmark against the org median")
    p.add_argument("--min-entries", type=int, default=50,
                   help="minimum tickets for a company to count as 'major'")
    main(p.parse_args())
