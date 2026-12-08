# Evaluating continuous glucose monitoring imputation under realistic sensor dropout

Code to reproduce the results of the paper.

## Run

Python 3.12.

```bash
git clone https://github.com/TheMexicanTarzan/health_data_imputation
cd health_data_imputation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_dataset_1.py
python run_dataset_2.py
```

Each script runs all analyses of one cohort; `run_dataset_2.py` adds the trial analysis. The run takes about 1 h for Dataset 1 and 2.5 h for Dataset 2 on a 24-core desktop. Run the scripts one after the other. An interrupted run resumes where it stopped; delete `results/` to start over.

## Output

- `figs/`: Figures 1-5 and the supplementary figure.
- `results/tables/`: result tables, as LaTeX and CSV.
- `results/`: all other numbers, including those quoted in the text (`text_numbers.json`).

## Data

Both cohorts are public datasets of the [Jaeb Center for Health Research](https://public.jaeb.org/datasets/diabetes): `data/` holds Dataset 1 (severe hypoglycaemia in older adults with type 1 diabetes) and `data_2/` Dataset 2 (JDRF CGM randomised trial). `dia_dia_hypo.csv` and `dataset2cgm.csv` are derived files with one row per participant-day.
