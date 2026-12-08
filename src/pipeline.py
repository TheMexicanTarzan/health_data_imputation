"""All analyses of one dataset, then figures and tables. Finished steps are skipped on restart."""

from __future__ import annotations

import argparse
import time
import warnings

from src import biomarkers, descriptives, figures, robustness, tables, trial
from src.paths import RESULTS, make_dirs

DATASETS = ("dataset_1", "dataset_2")
SEEDS = list(range(10))          # masking seeds; seed 0 is the main analysis
TRIAL_SEEDS = (0, 1, 2)


def _step(name: str, marker: str, func) -> None:
    """Run func unless the file marker shows that the step already finished."""
    done = RESULTS / "done" / marker
    if done.exists():
        print(f"== {name}: already done", flush=True)
        return
    print(f"== {name}", flush=True)
    t0 = time.perf_counter()
    func()
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{time.perf_counter() - t0:.0f} s\n")
    print(f"== {name}: finished in {time.perf_counter() - t0:.0f} s", flush=True)


ROUNDS = {"day": 7, "week": 2}   # at most this many reference units per participant


def _glucodensity(ds: str, unit: str) -> None:
    biomarkers.run_cohort(ds, unit, n_rounds=ROUNDS[unit])
    import pandas as pd
    per_unit = pd.read_csv(RESULTS / f"biomarkers_{ds}_{unit}.csv")
    biomarkers.summarize(per_unit).to_csv(RESULTS / f"biomarkers_{ds}_{unit}_summary.csv", index=False)


def run(ds: str, n_jobs: int = 3) -> None:
    make_dirs()
    steps = [
        ("cohort characteristics and dropout", "cohort", lambda: descriptives.cohort_summary(ds)),
        ("covariate tests on missingness", "covariates", lambda: descriptives.covariate_tests(ds)),
        ("time-of-day alignment", "alignment", lambda: descriptives.alignment(ds)),
        ("reconstruction model constants", "constants", lambda: descriptives.model_constants(ds)),
        ("two-anchor predictor check", "two_anchor", descriptives.check_two_anchor_formula),
        ("latent phenotype diagnostics", "phenotypes", lambda: descriptives.phenotypes(ds)),
        ("masking comparison, seeds 0-9", "collect", lambda: robustness.collect(SEEDS, [ds])),
        ("TWI, seed 0", "twi", lambda: robustness.twi(datasets=[ds], n_jobs=n_jobs)),
        ("TWI on standardised values", "twi_standardised",
         lambda: robustness.twi_standardised(ds, n_jobs=n_jobs)),
        ("participant train/test split", "traintest", lambda: robustness.train_test([ds])),
        ("ablation: raw scale", "ablation_raw", lambda: robustness.ablation_raw([ds])),
        ("ablation: ungated chained equations", "ablation_ungated",
         lambda: robustness.ablation_ungated(ds)),
        ("glucodensity preservation, days", "biomarkers_day", lambda: _glucodensity(ds, "day")),
        ("glucodensity preservation, weeks", "biomarkers_week",
         lambda: _glucodensity(ds, "week")),
    ]
    if ds == "dataset_2":
        steps.append(("between-arm trial contrasts", "trial", lambda: trial.run(TRIAL_SEEDS)))
    for name, key, func in steps:
        _step(f"{ds}: {name}", f"{ds}_{key}", func)

    other = [d for d in DATASETS if d != ds][0]
    needed = [f"{d}_{k}" for d in DATASETS
              for k in ("constants", "collect", "twi", "traintest", "ablation_raw",
                        "biomarkers_day", "biomarkers_week")] + ["dataset_2_trial"]
    if all((RESULTS / "done" / m).exists() for m in needed):
        print("== figures and tables", flush=True)
        figures.all_figures()
        tables.all_tables()
        print("== figures written to figs/, tables to results/tables/", flush=True)
    else:
        print(f"== run the {other} script to produce the figures and two-cohort tables",
              flush=True)


def main(ds: str) -> None:
    parser = argparse.ArgumentParser(description=f"All analyses of {ds}")
    parser.add_argument("--n-jobs", type=int, default=3,
                        help="parallel workers for TWI (default 3)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    run(ds, n_jobs=args.n_jobs)
