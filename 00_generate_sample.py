"""00_generate_sample.py -- synthetic service-desk export with KNOWN causes.

Writes sample_tickets.csv with the same column headers as config.yaml defaults.
Three effects are planted as ground truth so you can confirm each rung recovers them:

  1. FAULTY CI   'CI-ALPHA' (Vertex Freight) -> floods repeats + incident volume  [Rung 1]
  2. UNDERSTAFFED BOARD 'Network'            -> genuinely higher breach rate       [Rung 2]
  3. CONFOUNDED TECH 'M. Cole'               -> high RAW breach rate ONLY because   [Rung 2/3]
                                                they are handed the Critical/High
                                                tickets. After adjusting for priority
                                                their effect collapses. (Pearl's whole
                                                point: don't blame Cole.)

Breach probability is a function of priority + board + faulty-CI ONLY -- never
of tech. Any tech "signal" you see is pure confounding. Every entity here is
fully fictional; the CSV is regenerated from this script and is git-ignored.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
N = 4000
START = pd.Timestamp("2025-10-01")

# Fully-fictional companies. 'Vertex Freight' owns the planted faulty box.
companies = ["Acme Mfg", "Globex", "Initech", "Vertex Freight",
             "Umbrella Corp", "Soylent Corp", "Wayne Enterprises", "Stark Industries"]
comp_w = np.array([2.5, 3.0, 2.0, 4.0, 2.0, 1.5, 1.5, 1.5]); comp_w /= comp_w.sum()
boards = ["Help Desk", "Network", "Servers", "Projects"]
types = ["Incident", "Request", "Problem", "Change"]
items_by_type = {
    "Incident": ["Outage", "Slow Performance", "Login Failure", "Email Issue"],
    "Request":  ["New User", "Software Install", "Access Change", "Hardware Order"],
    "Problem":  ["Recurring Outage", "Root Cause", "Capacity"],
    "Change":   ["Patch", "Migration", "Config Change"],
}
priorities = ["Low", "Medium", "High", "Critical"]
techs = ["A. Diaz", "B. Okoro", "C. Lin", "D. Park", "M. Cole", "S. Dunn"]

FAULTY_CI = "CI-ALPHA"           # the planted flaky box (generic id, no real device)
FAULTY_CI_COMPANY = "Vertex Freight"

rows = []
for i in range(N):
    company = RNG.choice(companies, p=comp_w)
    ttype = RNG.choice(types, p=[0.55, 0.3, 0.08, 0.07])
    item = RNG.choice(items_by_type[ttype])
    board = RNG.choice(boards, p=[0.45, 0.22, 0.23, 0.10])

    # priority skew; Network + the faulty-CI client run a touch hotter
    pri_w = np.array([0.30, 0.40, 0.22, 0.08])
    if board == "Network":
        pri_w = pri_w + np.array([-0.05, -0.05, 0.05, 0.05])
    pri_w = np.clip(pri_w, 0.01, None); pri_w /= pri_w.sum()
    priority = RNG.choice(priorities, p=pri_w)

    # CONFOUNDING (both directions, no tech effect on breach):
    #   * M. Cole is the ESCALATION tech -> handed High/Critical work. Inflates
    #     Cole's RAW breach rate purely by case-mix (retraction #1, "confounded").
    #   * S. Dunn is the EASY-QUEUE tech -> handed Low/Medium work. Deflates
    #     Dunn's RAW breach rate, so Dunn looks safe until you standardize the
    #     case-mix and the rate rises (retraction #2, "masked risk").
    # techs order: [A. Diaz, B. Okoro, C. Lin, D. Park, M. Cole, S. Dunn]
    if priority in ("High", "Critical"):
        tech = RNG.choice(techs, p=[0.125, 0.125, 0.125, 0.125, 0.45, 0.05])
    else:
        tech = RNG.choice(techs, p=[0.155, 0.155, 0.155, 0.155, 0.04, 0.34])

    # FAULTY CI: Vertex Freight disproportionately points at CI-ALPHA
    if company == FAULTY_CI_COMPANY and ttype in ("Incident", "Problem") and RNG.random() < 0.45:
        config_item = FAULTY_CI
    else:
        config_item = f"{company[:3].upper()}-{RNG.integers(1, 40):02d}"

    entered = START + pd.Timedelta(hours=float(RNG.uniform(0, 180 * 24)))
    pri_idx = priorities.index(priority)
    base_hours = [6, 14, 26, 40][pri_idx]
    actual_hours = max(0.25, RNG.gamma(2.0, base_hours / 6.0))
    res_hours = actual_hours * RNG.uniform(1.5, 4.0)
    if board == "Network":           # understaffed -> slower
        res_hours *= 1.6
    if config_item == FAULTY_CI:     # flaky box -> slower + reopens
        res_hours *= 1.4
    resolved = entered + pd.Timedelta(hours=float(res_hours))

    # BREACH log-odds: priority + Network + faulty CI. NO tech term.
    logit = -2.3 + 0.95 * pri_idx
    if board == "Network":
        logit += 1.3
    if config_item == FAULTY_CI:
        logit += 1.0
    p_breach = 1 / (1 + np.exp(-logit))
    breached = RNG.random() < p_breach
    sla_status = "Resolved Late" if breached else "Resolved On Time"

    p_reopen = 0.04 + (0.30 if config_item == FAULTY_CI else 0.0) + 0.05 * pri_idx
    reopened = int(RNG.random() < min(p_reopen, 0.6))

    rows.append({
        "Ticket Nbr": 100000 + i,
        "Company": company,
        "Board": board,
        "Type": ttype,
        "SubType": "",
        "Item": item,
        "Priority": priority,
        "Status": "Closed",
        "Source": RNG.choice(["Phone", "Email", "Portal", "Monitor"]),
        "Resources": tech,
        "Date Entered": entered.strftime("%Y-%m-%d %H:%M:%S"),
        "Date Resolved": resolved.strftime("%Y-%m-%d %H:%M:%S"),
        "Date Closed": (resolved + pd.Timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
        "Configuration": config_item,
        "Agreement": f"{company} Managed",
        "Actual Hours": round(actual_hours, 2),
        "SLA Status": sla_status,
        "Reopened": reopened,
    })

df = pd.DataFrame(rows)
df.to_csv("sample_tickets.csv", index=False)
print(f"Wrote sample_tickets.csv  ({len(df)} tickets)")
print(f"  overall breach rate : {(df['SLA Status'] == 'Resolved Late').mean():.1%}")
print(f"  {FAULTY_CI} tickets   : {(df['Configuration'] == FAULTY_CI).sum()}")
print(f"  planted truth -> CI={FAULTY_CI} (repeats), board=Network (breach), "
      "tech=M.Cole is CONFOUNDED (not causal).")
