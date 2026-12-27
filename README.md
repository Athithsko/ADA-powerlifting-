# ADA-powerlifting
# At what age do powerlifters peak?

## Research Question

**At what age do powerlifters reach their best performance, and does this age differ between drug-tested and untested competitions?**

This project uses the OpenPowerlifting database (about 1 million raw, i.e. unequipped, performances after cleaning) and estimates the peak age with three approaches:
1. **Polynomial regression** with the degree chosen by cross-validation and a bootstrap on lifters for the confidence intervals
2. **Gaussian process** fitted on the mean Dots score at each age
3. **Machine learning**: a linear regression, a random forest and gradient boosting that predict the total

The paper is `report_ada.pdf` and the recording (about 15 minutes) is here: https://youtu.be/c1iG7DrffyY

## Setup

### Clone the repository
```bash
git clone https://github.com/Athithsko/ADA-powerlifting-.git
cd ADA-powerlifting-
```

The clone downloads about 170 MB and takes about 1 GB on disk, because the raw data is included.

### Install
```bash
pip install -r requirements.txt
```

The project was run with Python 3.12. `requirements.txt` fixes package versions that give exactly the results of the paper.

## Usage

```bash
python main.py
ls -l figures/  # the dates show that the figures were just rewritten
```

**Running time**: about 4 minutes in the course workspace (Nuvolos). No resource beyond the provided workspace is needed.

**Expected output**:
- The tables in `data/processed/` (filtering steps, peak ages, gaps, model scores)
- The figures in `figures/`
- A summary of the main results printed at the end, which finishes with "Analysis Done"

Each script in `Src/` can also be run alone (for example `python Src/reg.py`), as long as the scripts before it have already run.

## Project Structure

```
ADA-powerlifting-/
├── main.py                    # Entry point
├── README.md                  # This file
├── report_ada.pdf                  # Research paper
├── requirements.txt           # Pip dependencies
├── Src/
│   ├── tool_box.py            # Shared functions
│   ├── check_data.py          # Raw data check
│   ├── clean.py               # Data cleaning
│   ├── eda.py                 # Median curves, facts on the data
│   ├── reg.py                 # Polynomial regression
│   ├── gaussian_process.py    # Gaussian process
│   └── ml.py                  # Machine learning models
├── data/
│   ├── raw/                   # Raw dataset (20 files)
│   └── processed/             # Output tables
└── figures/                   # Output plots
```

`main.py` runs the scripts in this order: check_data, clean, eda, reg, gaussian_process, ml.

## Data

OpenPowerlifting (https://www.openpowerlifting.org), bulk CSV export of 31 October 2026, in the public domain. The raw dataset has 4,059,940 rows and 42 columns. It is stored in `data/raw/` as 20 CSV files of about 42 MB each (`powerlifting_part01.csv` to `powerlifting_part20.csv`), because GitHub does not accept files above 100 MB. Put back together, they give the original export: `check_data.py` checks that the 20 files are all there with the same header, and that they have 42 columns and 4,059,940 rows in total.

Cleaning (`clean.py`): I keep full power (SBD) and raw (unequipped) entries with a valid total, an age and a bodyweight, men and women only, and I remove the Texas high-school federations. 987,713 performances of 347,785 lifters remain. The number of rows removed at each step is in `data/processed/filter_log.csv`.

## Main Results

| Peak age (years) | Men tested | Men untested | Women tested | Women untested |
|------------------|-----------|--------------|--------------|----------------|
| Polynomial regression | 25.8 | 28.1 | 25.0 | 27.0 |
| Gaussian process | 25.5 | 29.6 | 24.0 | 24.2 |

- Men peak later in untested meets: 2.3 years later with the regression (95% interval 1.8 to 2.7) and 4.1 years later with the Gaussian process (3.3 to 4.9). In `ml.py`, the random forest and gradient boosting give 2 and 3 years, and the linear baseline only 1 year.
- For women, the methods disagree. The regression finds an untested peak 2.0 years later (1.0 to 2.9), but the Gaussian process finds a long plateau from about 24 to 33 years and no clear gap (0.2 years, -0.2 to 9.2).
- Gradient boosting predicts the total only a little better than the linear regression (MAE 60.6 kg against 63.1 kg).

## Reproducibility

All random operations use fixed seeds: 42 for the cross-validation folds, the bootstrap, the lifter sample and the machine learning models, and 42 to 45 for the draws of the four Gaussian processes. The package versions are fixed in `requirements.txt` too, because with scikit-learn 1.10 some peak ages of the random forest and gradient boosting move by 1 to 3 years.

On a computer with another type of processor, the cross-validation errors in `data/processed/ml_cv_results.csv` can change by about 0.1 kg, because the lifters are not put in the same folds. The chosen settings and all the other results stay the same.

## First version

The project was first written as Jupyter notebooks in the course workspace, then converted into the scripts in `Src/`, which were improved afterwards. I removed the notebooks from the final version because the scripts replace them. They can still be seen in the history of the repository, at commit section.

## Author

Athithiyan Rajeswaran

Advanced Data Analytics, HEC Lausanne, Autumn 2026