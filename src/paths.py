"""Input and output locations."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"          # every intermediate and numeric output
ROBUSTNESS = RESULTS / "robustness"      # per-participant error sums
TABLES = RESULTS / "tables"              # tables of the paper (CSV and LaTeX)
FIGURES = REPO_ROOT / "figs"             # figures of the paper


def make_dirs() -> None:
    for p in (RESULTS, ROBUSTNESS, TABLES, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
