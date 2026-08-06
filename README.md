# Causal Forensics Eval — the retractions are the receipt

**An eval that kills its own best-looking findings on a fixture where I planted the truth.**
The demo isn't "look what I found." It's "look what my tool _refuses to let me claim_ —
on data where I wrote the ground truth myself, so I know with certainty that the
retractions are correct."

Anyone can build a tool that finds problems. The differentiating engineering is a
tool that disproves its own headline findings on demand — a builder who runs it
against his own best guesses first, **and a README that discloses exactly where the
method breaks.** The disclosed limits are not a footnote here; they are the thesis.

```
Rung 1 (association) can't tell a cause from a confound.  Rung 2 (intervention) can.
It KEEPS the two causes I planted — the understaffed board, the flaky box — and
RETRACTS the two confounds I planted — the "worst" tech (innocent) and the "safe"
tech (a masked risk).  A separate uniform-lens mirror then shows a third, different
move: benchmarking a hand-picked subject against its peers instead of intuition.
That third move is a MECHANIC demo, not a defeat of a planted trap — and this README
says so, out loud, because honesty about that distinction is the whole point.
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
notice otherwise — so the Rung-4 numbers quoted below require the extras
(`pip install causal-learn dowhy`), they are not part of a bare `run_all.py`.

Prefer to step through it by hand:

```bash
python 00_generate_sample.py                    # write sample_tickets.csv (planted truth)
python 01_associate.py    --data sample_tickets.csv   # Rung 1: association  (suspects)
python 02_intervene.py    --data sample_tickets.csv   # Rung 2: intervention (cause vs confounding) <- the crux
python 03_counterfactual.py --data sample_tickets.csv # Rung 3: counterfactual (ranked fixes)
python 05_mirror.py       --data sample_tickets.csv   # org-wide HHI uniform-lens mirror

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

Note what the generator does **not** plant: **any per-company concentration signal.**
Tech is assigned by ticket priority, never by company — so no company is written to be
"over-concentrated." Hold that thought; it is why the mirror below is a mechanic demo,
not a third planted trap.

On data where I know every answer, the question that makes a forensic tool trustworthy
is: **does the machine retract the two confounds I planted as traps and keep the two
causes I planted as real?**

---

## What each rung does

| Rung                   | Question                           | Script                 | What it can and cannot do                                                                                                                 |
| ---------------------- | ---------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 1 — Association        | "What co-occurs with breaches?"    | `01_associate.py`      | Pareto, chronic repeats, lift, Cramér's V. **Surfaces suspects. Cannot tell cause from confounding.**                                     |
| 2 — Intervention       | "What _causes_ breaches?"          | `02_intervene.py`      | g-formula standardization + logistic odds ratios, backdoor-adjusted on `{priority, ticket_type}`. **Separates cause from case-mix — only when that adjustment set is valid (see limits).** |
| 3 — Counterfactual     | "What would have prevented them?"  | `03_counterfactual.py` | Flip one lever per breached ticket, sum avoided breaches. **Ranks fixes. Proves nothing.**                                                |
| Mirror — Uniform lens  | "Is this finding just unfair aim?" | `05_mirror.py`         | Same HHI concentration scorecard for **every** entity. **Refuses to let you benchmark one subject against intuition instead of its peers.** |
| (opt) Discovery        | "What is the DAG?"                 | `04_discover.py`       | PC structure learning + DoWhy backdoor estimate + **placebo refuter** (which cannot detect reverse causation — see limits).               |

**Rung 2 is the one that matters.** The estimator is the g-formula (direct standardization):

```
adjusted_rate(T = t) = Σ_z  P(breach | T = t, Z = z) · P(Z = z)
```

In English: _what would each treatment level's breach rate be if every level faced the
same population mix of priorities and ticket types?_ A treatment whose raw rate is high
but whose adjusted rate collapses to baseline was never causal — it was confounded
(Simpson's paradox). A logistic-regression odds ratio with a CI runs alongside as a cross-check.

---

## The retractions — reproduced on the planted-truth fixture

These are the findings a competent analyst _would_ have shipped from Rung 1, and that this
tool kills. **Numbers below are the actual output of this repo** (seed 7); base breach
rate **32.1%**. The first two are defeats of genuinely-planted confounds and hold under
_any_ seed; the third is a demonstration of the mirror mechanic and is honestly labeled
as such.

### Retraction 1 — "This tech is losing us money" → CONFOUNDED (planted confound)

Leaderboard headline: `M. Cole`, the worst tech on the board. Backdoor adjustment on
`{priority, ticket_type}`:

```
M. Cole:  raw 51.9%  →  adjusted 31.4%   (base 32.1%)   verdict: CONFOUNDED
          logistic OR 1.08, 95% CI [0.83, 1.41]  — crosses 1, no effect
```

Cole's entire signal was Simpson's paradox: within every priority stratum Cole is
average, but Cole _lives_ in the high-priority strata. I planted zero tech effect; the
tool recovered zero. The "money-losing tech" was the escalation engineer doing their job.
This retraction fires in 100% of bootstrap resamples and is top-raw at every seed.

### Retraction 2 — the inverse trap: a "fine" tech that is actually a MASKED risk (planted confound)

False reassurance is as dangerous as false blame. `S. Dunn` looks clean — _below_ baseline
— the kind of name you'd never flag. But Dunn is handed _easy_ tickets:

```
S. Dunn:  raw 22.3%  →  adjusted 29.5%   (base 32.1%)   verdict: MASKED
          logistic OR 0.85, 95% CI [0.66, 1.09]
```

Standardize to a common case-mix and Dunn adjusts _up_ toward baseline. The same machinery
that exonerates Cole refuses to exonerate Dunn. It is not pro-tech or anti-tech. It is
anti-confounding in both directions. (Honest note: Dunn is boundary-close — the −0.072
point gap sits ~1.2× past the 0.06 cut and the verdict fires in ~80% of bootstraps, vs
Cole's 100%. Real, but nearer the line.)

### The mirror mechanic — "this client is dangerously concentrated" inverts under a uniform lens

**This is not a defeat of a planted trap** — the generator plants no company-concentration
signal (see the fixture note above). It is a demonstration of a different mechanic: the
uniform-lens mirror computes the same Herfindahl–Hirschman Index
(`HHI = Σ_tech (tech_hours / total_hours)²`) for **every** major entity, so no single
subject can be benchmarked against intuition alone.

```
Acme Mfg HHI 0.1735   vs   org median HHI 0.1859      rank 1 of 8 (least concentrated)
          → RETRACTED: Acme is BELOW the org median — LESS concentrated than typical.
```

On seed 7 the "over-concentrated Acme" headline inverts the moment the same metric is
applied to everyone. **But because nothing in the data-generating function determines a
company's concentration, this result is a property of one random realization, not a
planted truth:** re-generate the fixture on a different seed and Acme's rank scrambles
(on some seeds it lands _most_ concentrated, where the mirror would _not_ retract it).
So this shows the mirror _works as a mechanic_ — apply one lens to everyone, let peers
be the benchmark — without pretending it defeated a trap I built. The mirror gate is
genuinely bidirectional: on a fixture with a real 88%-concentrated entity it does **not**
retract, it says "take it to the ladder."

---

## The survivors — the planted true causes

A falsifier that retracts _everything_ is as useless as one that retracts nothing. The test
is whether it keeps what is real. Both planted causes run the gauntlet and survive:

**Network board (understaffed, planted +1.3 log-odds):**

```
Rung 1:  raw 54.0%, lift 1.68 over base  (a suspect — but so was Cole)
Rung 2:  g-formula  0.540 → 0.499   (barely moves; hot even at a common case-mix)
         logistic   OR 3.14, 95% CI [2.61, 3.77]   — clear of 1
Rung 4:  DoWhy backdoor ATE +0.232;  placebo-treatment refuter → +/-0.04  → PASS  (needs optional extras)
```

**Faulty config item `CI-ALPHA` (flaky box, planted +1.0 log-odds):**

```
Rung 2:  raw 42.2% → adjusted 42.1%   (stays elevated, well above base 32.1%)
Rung 1:  dominates the chronic-repeats table
         ("Vertex Freight | CI-ALPHA | Incident" = 202 recurrences)
```

(Honest note on `CI-ALPHA`: its survival rests on the g-formula + the chronic-repeats table
+ Rung 4, **not** on a logistic OR — the config-item logit is singular and does not converge.
And ~half its adjustment cells fall back to the raw rate, so "adjusted 0.421" is partly its
own raw 0.422 carried through. The conclusion — the effect is flat across the priority axis,
i.e. genuinely causal, not case-mix — is right; the method partly arrives there by copying
raw when a stratum is too thin to standardize. This is exactly the sparse-cell issue the
limits section owns below.)

So the survivors are **exactly and only** the causes I wrote into the data-generating
function. The machine kept the truth and killed the confounds.

For contrast, here's what Rung 1 alone hands you — the true causes and the confound, ranked
together with no way to tell them apart:

```
Lift table (base 32.1%):  Critical 2.27 · Network 1.68 · M. Cole 1.62 · High 1.54 · CI-ALPHA 1.32
```

Rung 3 then turns the _survivors_ into a ranked fix list (model-based breaches avoided):
de-escalate priority (≈213, 16.6%) · route off the Network board (≈130, 10.1%) ·
replace `CI-ALPHA` (≈34, 2.6%). Every top lever targets a planted true cause. (Rung 3 is
_told_ which config item to swap via `CHRONIC_CI_MARKER`; it does not _discover_ the faulty
box — it costs out a fix for a box you point it at, and emits no verdict.)

---

## The thesis

> On a dataset where I know the ground truth — because I planted it — the machinery
> **retracts the two confounds I planted as traps** (the money-losing tech, the
> falsely-reassuring tech) and **keeps the two causes I planted as real** (the
> understaffed board, the faulty box). A separate uniform-lens mirror demonstrates
> benchmarking a hand-picked subject against its peers — a real mechanic, not a third
> planted defeat, and labeled that way. **That is why I trust it when I can't see the
> answer, and it is also why the next section tells you exactly where it stops working.
> The retractions — and the disclosed limits — are the receipt.**

The synthetic fixture isn't a toy. It's the calibration standard. You don't trust a scale
until you've put a known weight on it — `00_generate_sample.py` is the known weight.

---

## Assumptions & where this breaks

This is the load-bearing section. A forensic tool that can't show you where its own verdict
becomes invalid hasn't earned the right to tell you what to keep. Every limit below was found
by pointing the tool's own adversarial discipline back at itself.

### The one assumption everything rests on

**Rung 2's verdict is valid only when `{priority, ticket_type}` is a valid backdoor set for
the treatment — and the tool never checks that it is.** Backdoor adjustment removes exactly
the confounding you named in the adjustment set, no more and no less. The g-formula is only
as good as the DAG behind it, and the DAG is a human assumption declared in `config.yaml`. On
this fixture the assumption holds because I built the DGP to make it hold. On real data it is
a claim you must defend, not a property the code verifies.

### The three ways a wrong adjustment set breaks it

Feed the same engine a world with a different causal structure and it will present
assumption-dependent output as if it were structure-agnostic proof:

- **Collider bias → phantom cause.** If the adjustment set contains a common _child_ of
  treatment and outcome, conditioning on it _opens_ a spurious path. The engine will invent a
  significant effect (a confident OR well above 1) for a variable that causes nothing.
- **Mediator adjustment → a real cause wrongly retracted.** If an adjustment variable sits
  _on_ the causal path (a mediator), conditioning on it blocks the very effect you're trying
  to measure. A genuine total cause then reads CONFOUNDED (OR ≈ 1) — the _same_ statistical
  signature as the correct Cole retraction, so the output gives you no way to tell the two apart.
- **Reverse causation → a false finding certified through every gate.** If the outcome
  actually causes the "treatment," the association is large, survives conditioning, shows a
  huge OR, and raises **no** confound flag. **And Rung 4's placebo refuter passes it.** This is
  the sharpest failure and it is structural, not a bug:

  > **The placebo refuter cannot detect reverse causation, by construction.** It permutes the
  > treatment and confirms the adjusted association collapses toward zero. But permutation
  > collapses _any_ real adjusted association toward zero — so a large, genuine-looking
  > association _always_ "passes." The refuter tests fragility-to-permutation, not the
  > _direction_ of causation. The engine holds ticket timestamps that could reason about
  > order-of-events, and it never uses them. A temporal check is the fix; this version does
  > not have one.

All three failure modes trace to the same blind, fixed adjustment step, and all of the
"self-falsification" gates (the CONFOUNDED/MASKED verdicts, the mirror, the placebo refuter)
run _downstream_ of it — so **none of them can catch an adjustment-set error.** The honest
posture: this is the known boundary of backdoor adjustment. Disclosed, it is evidence of the
method's sophistication; hidden, it would be the thing that gets you.

### Statistical-validity limits in the default output

- **The `config_item` rung over-retracts sparse levels.** Rung 2 prints confident verdicts on
  config items with only ~20–27 tickets (e.g. `GLO-11: MASKED`). Under bootstrap these are
  coin-flips: each fires only 30–69% of the time and **every one flips sign** across resamples
  (CONFOUNDED and MASKED are opposite meanings). Cause: a 16-cell `priority × ticket_type`
  stratification at `min_n=20` leaves ~1.25 observations per cell, so singleton/empty cells
  fall back to the raw rate. Only the genuine `CI-ALPHA` (n≈244) is stable enough to trust.
  Read the odds-ratio CIs, not the point estimate, on any thin level — and honestly, get more
  data.
- **No multiplicity control anywhere.** The rung emits many verdicts with no FDR/Bonferroni
  correction, and the `abs(raw − adj) ≥ 0.06` decision threshold carries no uncertainty band.
  Across dozens of levels, some cross 0.06 on noise alone. A per-cell count guard and an
  interval on the gap are the fix; this version ships neither.

### The rest of the honest ledger

- **Rung 3 counterfactuals are model implications, not proof.** They flip a lever in a fitted
  logistic model and read off predicted breaches avoided. They _rank_ fixes; they do not
  _guarantee_ them. The only true intervention evidence is to change one thing for real and
  re-measure — the scripts say so in their own output.
- **Discovery proposes; domain knowledge disposes.** The PC algorithm sketches a graph from
  observational independence tests and _cannot orient every edge_ (its output here is
  undirected). It is a hypothesis to argue with, never a conclusion.
- **This is a reproduction pipeline, not a pytest assertion harness.** "Eval" here means the
  headline numbers reproduce byte-for-byte from a fixed seed; it does not yet mean a test suite
  asserts them. A reproduction test over the headline numbers is the obvious next gate.
- **Synthetic ≠ field.** The fixture is _cleaner_ than reality — I generated it. Real exports
  have missing dates, dirty SLA strings, ambiguous CIs, and degenerate slices that will crash
  an unguarded stage. This repo proves the _logic_ is sound; it does not prove any particular
  real finding. That always requires the re-measure step.

None of these are escapes. They are the reason the method _leads with_ its own retractions and
its own boundaries instead of its own conclusions.

---

## Files

```
00_generate_sample.py   synthetic planted-truth fixture (the known weight on the scale)
01_associate.py         Rung 1 — association: Pareto, chronic repeats, lift, Cramér's V
02_intervene.py         Rung 2 — intervention: g-formula + logistic odds ratios  (the crux)
03_counterfactual.py    Rung 3 — counterfactual: model-based ranked fix list
04_discover.py          Rung 4 — optional: PC structure learning + DoWhy refutation
05_mirror.py            org-wide HHI uniform-lens mirror (the mirror mechanic)
cwrca.py                shared: load/canonicalize export, derive outcomes, detect repeats, model helper
config.yaml             column mapping + SLA rule + backdoor adjustment set
run_all.py              runs 00→01→02→03→05 (→04 if optional deps present)
requirements.txt        core deps (+ notes on the optional Rung-4 extras)
```

_Provenance: the method was forged on real forensic RCA work. Every number, entity, and
retraction in this repo runs on the synthetic planted-truth fixture — no client data is
present, and none is required to reproduce any claim above._

## License

MIT — see [`LICENSE`](./LICENSE). Copyright (c) 2026 Jace Ryan.
