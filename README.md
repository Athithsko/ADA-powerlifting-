# At what age do powerlifters peak?

This project uses the OpenPowerlifting database to estimate the age at which competitive powerlifters reach their best total, and whether that age differs between drug-tested and untested competitions.

## Install

pip install -r requirements.txt

## Run, in this order

Open each notebook and run it from top to bottom. Each one loads the shared functions from `Tool_Box.ipynb`.

1. `Check_Data.ipynb` checks that the 20 data files in `data/raw/` are complete (4,059,940 rows, 42 columns).
2. `Clean.ipynb` filters the data and saves `data/processed/opl_clean.parquet` (987,713 performances).
3. `Eda.ipynb` draws the median age curves.
4. `Reg.ipynb` estimates the peak age with a polynomial regression whose degree is chosen by cross-validation, with bootstrap confidence intervals.
5. `Gaussian process .ipynb` estimates the age curve with a Gaussian process (needs the outputs of 3 and 4).
6. `ML.ipynb` compares a linear regression, a random forest and gradient boosting, analyses their errors and ranks the variables by permutation importance.

Figures are saved in `figures/`, tables in `data/processed/`. Running time: about 15 minutes in the course workspace. No resource beyond the provided workspace is needed.

## Data

OpenPowerlifting (https://www.openpowerlifting.org), bulk CSV export of 31 October 2026. The data is in the public domain. It is stored in `data/raw/` as 20 CSV files of about 42 MB each (`powerlifting_part01.csv` to `powerlifting_part20.csv`), split from the original export to fit GitHub's 100 MB file limit; every file has the same header, and put back together they give the original export.
