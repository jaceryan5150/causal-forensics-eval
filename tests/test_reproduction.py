"""tests/test_reproduction.py -- deterministic reproduction test (seed 7).

Regenerates the planted-truth fixture (00_generate_sample.py bakes in
np.random.default_rng(7)) and re-runs the intervention rung, then ASSERTS the
headline numbers so the repo earns the word "eval":

  * M. Cole  -> CONFOUNDED verdict   (raw breach rate inflated by case-mix;
                                       adjusted rate collapses toward baseline)
  * S. Dunn  -> MASKED verdict        (raw looks safe; adjusted rate rises)
  * Network board odds ratio > 2.6    (a genuine causal lever, clear of 1)
  * base rate ~ 0.321                 (the planted overall breach rate)

These cover the REPRODUCIBLE CORE (association / intervention rungs 0-2), which
needs only the deps in requirements.txt. Rung 4 (structure learning + DoWhy
refutation, 04_discover.py) needs optional extras (causal-learn / dowhy); its
numbers are intentionally NOT asserted here and are skipped when the extras are
absent -- see _rung4_available() below.

Run:  python tests/test_reproduction.py      # plain runner, no pytest needed
  or: pytest tests/test_reproduction.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"

# --- verdict rule, mirrored from 02_intervene.py (flip threshold 0.06) ---------
FLIP_THRESHOLD = 0.06


def _verdict(raw_minus_adj: float) -> str:
    """Same classification 02_intervene.py prints for a standardized level."""
    if abs(raw_minus_adj) < FLIP_THRESHOLD:
        return "STABLE"
    return "CONFOUNDED" if raw_minus_adj > 0 else "MASKED"


def _rung4_available() -> bool:
    try:
        import dowhy  # noqa: F401
        import causallearn  # noqa: F401
        return True
    except Exception:
        return False


# --- pipeline driver -----------------------------------------------------------
def _run(step: str, *cli: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO / step), *cli],
        cwd=REPO, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{step} {' '.join(cli)} exited {proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


_GENERATED = False


def _ensure_pipeline() -> None:
    """Regenerate the seed-7 fixture and run the intervention rung once."""
    global _GENERATED
    if _GENERATED:
        return
    _run("00_generate_sample.py")
    _run("02_intervene.py", "--data", "sample_tickets.csv")  # all treatments
    _GENERATED = True


# --- assertions ----------------------------------------------------------------
def test_cole_confounded_and_dunn_masked() -> None:
    _ensure_pipeline()
    tech = pd.read_csv(OUT / "intervene_tech_standardized.csv")

    cole = tech[tech["level"] == "M. Cole"].iloc[0]
    dunn = tech[tech["level"] == "S. Dunn"].iloc[0]

    # M. Cole: high raw, collapses to base after backdoor adjustment -> CONFOUNDED
    assert _verdict(cole["raw_minus_adj"]) == "CONFOUNDED", cole.to_dict()
    assert cole["raw_rate"] > 0.45, cole.to_dict()
    base = float(tech["base_rate"].iloc[0])
    assert abs(cole["adjusted_rate"] - base) < 0.03, cole.to_dict()

    # S. Dunn: safe-looking raw, rises after adjustment -> MASKED
    assert _verdict(dunn["raw_minus_adj"]) == "MASKED", dunn.to_dict()
    assert dunn["raw_rate"] < dunn["adjusted_rate"], dunn.to_dict()


def test_network_board_odds_ratio_above_2_6() -> None:
    _ensure_pipeline()
    board = pd.read_csv(OUT / "intervene_board_oddsratios.csv")
    network = board[board["level_vs_ref"] == "Network"].iloc[0]
    assert network["odds_ratio"] > 2.6, network.to_dict()
    assert network["ci_low"] > 1.0, network.to_dict()  # clear of no-effect


def test_base_rate_is_planted_value() -> None:
    _ensure_pipeline()
    tech = pd.read_csv(OUT / "intervene_tech_standardized.csv")
    base = float(tech["base_rate"].iloc[0])
    assert abs(base - 0.321) < 0.005, f"base_rate={base}"


# --- plain runner (no pytest dependency) ---------------------------------------
if __name__ == "__main__":
    tests = sorted(
        (name, fn) for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    )
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures.append(name)
            print(f"FAIL  {name}: {exc}")

    if not _rung4_available():
        print("SKIP  rung-4 (structure learning + DoWhy) -- optional deps absent")

    if failures:
        print(f"\n{len(failures)} of {len(tests)} reproduction checks FAILED.")
        sys.exit(1)
    print(f"\nAll {len(tests)} reproduction checks passed.")
