# Causal Forensics Eval — the retractions are the receipt

**An eval that kills its own best-looking findings on a fixture where I planted the truth.**
The demo isn't "look what I found." It's "look what my tool _refuses to let me claim_ —
on data where I wrote the ground truth myself, so I know with certainty that the
retractions are correct."

Anyone can build a tool that finds problems. The differentiating engineering is a
tool that disproves its own headline findings on demand — and a builder who runs it
against his own best guesses first.

```
Rung 1 (association) hands you 5 suspects.  Rung 2 (intervention) keeps 2 and kills 3.
The 3 it kills are traps I planted.  The 2 it keeps are causes I planted.  That's the receipt.
```

---

## Clone and run in 2 minutes

Requires Python 3.10+. Uses `numpy / pandas / scipy / statsmodels / scikit-learn / pyyaml`.

```bash
# 1. environment
python -m venv venv && source venv/bin/activate      # (or: uv venv venv && source venv/bin/activate)
pip install -r requirements.txt

# 2. run the whole thing (generates the fixture, walks every rung)
python run_all.py
```

That's it. `run_all.py` generates the synthetic fixture and runs rungs 0→1→2→3 plus
the org-wide mirror, writing CSV/Markdown artifacts to `outputs/`. Rung 4 (discovery)
runs automatically **if** its optional heavy deps are present, and is skipped with a
notice otherwise.

Prefer to step through it by hand:

```bash
python 00_generate_sample.py                    # write sample_tickets.csv (planted truth)
python 01_associate.py    --data sample_tickets.csv   # Rung 1: association  (suspects)
python 02_intervene.py    --data sample_tickets.csv   # Rung 2: intervention (cause vs confounding) <- the crux
python 03_counterfactual.py --data sample_tickets.csv # Rung 3: counterfactual (ranked fixes)
python 05_mirror.py       --data sample_tickets.csv   # org-wide HHI fairness mirror

# Optional Rung 4 (structure learning + DoWhy refutation), heavy deps:
pip install causal-learn dowhy
python 04_discover.py --data sample_tickets.csv --treatment board
```

The fixture (`sample_tickets.csv`) and `outputs/` are git-ignored — they're regenerated
deterministically (`np.random.default_rng(7)`), never committed.

---

## The fixture: planting truth so I can audit the truth-finder

`00_generate_sample.py` writes 4,000 synthetic service-desk tickets. Every entity is
fictional (companies `Acme Mfg`, `Globex`, `Initech`, `Vertex Freight`, …; techs
`A. Diaz`, `B. Okoro`, `C. Lin`, `D. Park`, `M. Cole`, `S. Dunn`). The SLA-breach
outcome is generated from a log-odds I fully control, and **only** these terms:

```
logit(breach) = -2.3 + 0.95 * priority_index
                + 1.3  if board == "Network"          # understaffed board  (real cause)
                + 1.0  if config_item == "CI-ALPHA"    # flaky box           (real cause)
```

Read that carefully. The planted **true causes** are priority, the **Network board**,
and a **faulty config item `CI-ALPHA`**. There is **no tech term**. None. Any signal you
ever see attached to a person is, by construction, pure confounding — because I planted
the confounding too:

- **`M. Cole`** is the escalation tech, handed High/Critical tickets (p≈0.45 vs 0.05).
  Cole _will_ top the naive leaderboard. Cole is innocent.
- **`S. Dunn`** is the easy-queue tech, handed Low/Medium tickets (p≈0.34 vs 0.04).
  Dunn _will_ look safe on the leaderboard. Dunn is a masked risk.

On data where I know every answer, the only question that makes a forensic tool
trustworthy is: **does the machine retract the claims I planted as traps and keep the
ones I planted as real?**

---

## What each rung does

| Rung                   | Question                           | Script                 | What it can and cannot do                                                                                                                 |
| ---------------------- | ---------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 1 — Association        | "What co-occurs with breaches?"    | `01_associate.py`      | Pareto, chronic repeats, lift, Cramér's V. **Surfaces suspects. Cannot tell cause from confounding.**                                     |
| 2 — Intervention       | "What _causes_ breaches?"          | `02_intervene.py`      | g-formula standardization + logistic odds ratios, backdoor-adjusted on `{priority, ticket_type}`. **Separates cause from case-mix.**      |
| 3 — Counterfactual     | "What would have prevented them?"  | `03_counterfactual.py` | Flip one lever per breached ticket, sum avoided breaches. **Ranks fixes. Proves nothing.**                                                |
| Mirror — Fairness gate | "Is this finding just unfair aim?" | `05_mirror.py`         | Same HHI concentration scorecard for **every** entity. **Kills findings that only look bad because you pointed the lens at one subject.** |
| (opt) Discovery        | "What is the DAG?"                 | `04_discover.py`       | PC structure learning + DoWhy backdoor estimate + **placebo refuter**.                                                                    |

**Rung 2 is the one that matters.** The estimator is the g-formula (direct standardization):

```
adjusted_rate(T = t) = Σ_z  P(breach | T = t, Z = z) · P(Z = z)
```

In English: _what would each treatment level's breach rate be if every level faced the
same population mix of priorities and ticket types?_ A treatment whose raw rate is high
but whose adjusted rate collapses to baseline was never causal — it was confounded
(Simpson's paradox). A logistic-regression odds ratio with a CI runs alongside as a cross-check.

---

## The three retractions — reproduced on the rigged fixture

These are the findings a competent analyst _would_ have shipped from Rung 1, and that this
tool kills. **Numbers below are the actual output of this repo** (seed 7); base breach
rate **32.1%**.

### Retraction 1 — "This tech is losing us money" → CONFOUNDED

Leaderboard headline: `M. Cole`, the worst tech on the board. Backdoor adjustment on
`{priority, ticket_type}`:

```
M. Cole:  raw 51.9%  →  adjusted 31.4%   (base 32.1%)   verdict: CONFOUNDED
          logistic OR 1.08, 95% CI [0.83, 1.41]  — crosses 1, no effect
```

Cole's entire signal was Simpson's paradox: within every priority stratum Cole is
average, but Cole _lives_ in the high-priority strata. I planted zero tech effect; the
tool recovered zero. The "money-losing tech" was the escalation engineer doing their job.

### Retraction 2 — "This client is dangerously concentrated" → killed by the mirror

Headline: `Acme Mfg`'s work is piled onto too few hands. The uniform-lens mirror computes
the same Herfindahl–Hirschman Index (`HHI = Σ_tech (tech_hours / total_hours)²`) for every
major entity:

```
Acme Mfg HHI 0.1735   vs   org median HHI 0.1859      rank 1 of 8 (least concentrated)
          → RETRACTED: Acme is BELOW the org median — LESS concentrated than typical.
```

The finding inverts the moment the same metric is applied to everyone instead of to Acme
alone. The mirror doesn't argue; it refuses to let you benchmark one subject against
intuition instead of against its peers.

### Retraction 3 — the inverse trap: a "fine" tech that is actually a MASKED risk

False reassurance is as dangerous as false blame. `S. Dunn` looks clean — _below_ baseline
— the kind of name you'd never flag. But Dunn is handed _easy_ tickets:

```
S. Dunn:  raw 22.3%  →  adjusted 29.5%   (base 32.1%)   verdict: MASKED
          logistic OR 0.85, 95% CI [0.66, 1.09]
```

Standardize to a common case-mix and Dunn adjusts _up_ toward baseline. The same machinery
that exonerates Cole refuses to exonerate Dunn. It is not pro-tech or anti-tech. It is
anti-confounding in both directions.

---

## The survivors — the planted true causes

A falsifier that retracts _everything_ is as useless as one that retracts nothing. The test
is whether it keeps what is real. Both planted causes run the gauntlet and survive:

**Network board (understaffed, planted +1.3 log-odds):**

```
Rung 1:  raw 54.0%, lift 1.68 over base  (a suspect — but so was Cole)
Rung 2:  g-formula  0.540 → 0.499   (barely moves; hot even at a common case-mix)
         logistic   OR 3.14, 95% CI [2.61, 3.77]   — clear of 1
Rung 4:  DoWhy backdoor ATE +0.232;  placebo-treatment refuter → +/-0.04  → PASS
```

**Faulty config item `CI-ALPHA` (flaky box, planted +1.0 log-odds):**

```
Rung 2:  raw 42.2% → adjusted 42.1%   (stays elevated, well above base 32.1%)
Rung 1:  dominates the chronic-repeats table
         ("Vertex Freight | CI-ALPHA | Incident" = 202 recurrences)
```

So the survivors are **exactly and only** the causes I wrote into the data-generating
function. The machine kept the truth and killed the traps.

For contrast, here's what Rung 1 alone hands you — the true causes and the trap, ranked
together with no way to tell them apart:

```
Lift table (base 32.1%):  Critical 2.27 · Network 1.68 · M. Cole 1.62 · High 1.54 · CI-ALPHA 1.32
```

Rung 3 then turns the _survivors_ into a ranked fix list (model-based breaches avoided):
de-escalate priority (≈213, 16.6%) · route off the Network board (≈130, 10.1%) ·
replace `CI-ALPHA` (≈34, 2.6%). Every top lever targets a planted true cause.

---

## The thesis

> On a dataset where I know the ground truth — because I planted it — the machinery kills
> the three claims I planted as traps (the money-losing tech, the over-concentrated client,
> the falsely-reassuring tech) and keeps the two I planted as real (the understaffed board,
> the faulty box). **That is why I trust it when I can't see the answer. The retractions
> are the receipt.**

The synthetic fixture isn't a toy. It's the calibration standard. You don't trust a scale
until you've put a known weight on it — `00_generate_sample.py` is the known weight.

---

## Honest limitations

I would not be making the above argument honestly if I buried these.

1. **Backdoor adjustment only removes the confounding you named.** It blocks
   `{priority, ticket_type}` because I _put those in the adjustment set_. An unmeasured
   common cause I never thought of can still fool every rung. The g-formula is exactly as
   good as the DAG behind it, and the DAG is a human assumption.
2. **Rung 3 counterfactuals are model implications, not proof.** They flip a lever in a
   fitted logistic model and read off predicted breaches avoided. They _rank_ fixes; they
   do not _guarantee_ them. The only true Rung-2 evidence is to change one thing for real
   and re-measure — the scripts say so in their own output.
3. **Discovery proposes; domain knowledge disposes.** The PC algorithm sketches a graph
   from observational independence tests and _cannot orient every edge_ (its output here is
   undirected). It is a hypothesis to argue with, never a conclusion.
4. **Small-n levels swing wildly under adjustment.** In `02_intervene.py`'s config-item
   table, items with ~20 tickets flip between "fine" and "42%" on noise alone. Those need
   the odds-ratio CIs, not the point estimate, and honestly need more data. `CI-ALPHA`
   (n≈244) is the only config-item verdict stable enough to trust.
5. **Synthetic ≠ field.** The fixture is _cleaner_ than reality — I generated it. Real
   exports have missing dates, dirty SLA strings, and ambiguous CIs. This repo proves the
   _logic_ is sound; it does not prove any particular real finding. That always requires
   the re-measure step.

None of these are escapes. They are the reason the method _leads with_ its own retractions
instead of its own conclusions. A forensic tool that can't show you what it's willing to
take back hasn't earned the right to tell you what to keep.

---

## Files

```
00_generate_sample.py   synthetic planted-truth fixture (the known weight on the scale)
01_associate.py         Rung 1 — association: Pareto, chronic repeats, lift, Cramér's V
02_intervene.py         Rung 2 — intervention: g-formula + logistic odds ratios  (the crux)
03_counterfactual.py    Rung 3 — counterfactual: model-based ranked fix list
04_discover.py          Rung 4 — optional: PC structure learning + DoWhy refutation
05_mirror.py            org-wide HHI fairness mirror (retraction #2)
cwrca.py                shared: load/canonicalize export, derive outcomes, detect repeats, model helper
config.yaml             column mapping + SLA rule + backdoor adjustment set
run_all.py              runs 00→01→02→03→05 (→04 if deps present)
requirements.txt        core deps (+ notes on the optional Rung-4 extras)
```

_Provenance: the method was forged on a real forensic engagement under NDA. Every number,
entity, and retraction in this repo runs on the synthetic planted-truth fixture — no
client data is present, and none is required to reproduce any claim above._
