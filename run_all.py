"""run_all.py -- run the whole eval end to end.

Sequence:
  00_generate_sample.py   -> writes the synthetic planted-truth fixture
  01_associate.py         -> Rung 1: association (suspects)
  02_intervene.py         -> Rung 2: intervention (cause vs confounding)  <- the crux
  03_counterfactual.py    -> Rung 3: counterfactual (ranked fixes)
  05_mirror.py            -> org-wide HHI fairness mirror (retraction #2)
  04_discover.py          -> OPTIONAL structure learning + refutation (only if
                             causal-learn / dowhy are installed, or with --with-discovery)

Each step runs as its own subprocess using the SAME interpreter that launched
this script, so `python run_all.py` inside the venv just works. CSV + markdown
artifacts land in outputs/.

Run:  python run_all.py
      python run_all.py --with-discovery      # force-run Rung 4 (needs extras)
"""
import argparse
import subprocess
import sys


def run(step: str, *cli: str) -> None:
    print("\n" + "#" * 78)
    print(f"# {step} {' '.join(cli)}")
    print("#" * 78, flush=True)
    subprocess.run([sys.executable, step, *cli], check=True)


def discovery_available() -> bool:
    try:
        import dowhy  # noqa: F401
        import causallearn  # noqa: F401
        return True
    except Exception:
        return False


def main(a: argparse.Namespace) -> None:
    run("00_generate_sample.py")
    run("01_associate.py", "--data", a.data)
    run("02_intervene.py", "--data", a.data)
    run("03_counterfactual.py", "--data", a.data)
    run("05_mirror.py", "--data", a.data, "--subject", a.subject)

    if a.with_discovery or discovery_available():
        run("04_discover.py", "--data", a.data, "--treatment", "board")
    else:
        print("\n[skip] 04_discover.py -- causal-learn / dowhy not installed. "
              "Install the optional extras and re-run, or pass --with-discovery. "
              "The core ladder (00-03) + mirror (05) is complete without it.")

    print("\nDone. Artifacts written to outputs/.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sample_tickets.csv")
    p.add_argument("--subject", default="Acme Mfg",
                   help="entity the mirror benchmarks (retraction #2)")
    p.add_argument("--with-discovery", action="store_true",
                   help="force-run Rung 4 even if it looks uninstalled")
    main(p.parse_args())
