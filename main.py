

# # Main
# It runs all the Python scripts of the project in the right order
# and shows the main results.



import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from IPython.display import display, Image


# the  Project paths

# On Nuvolos the kernel starts in /files and not in the Project folder
BASE_DIR = Path("/files/Project/Src")

if not (BASE_DIR / "check_data.py").exists():
    BASE_DIR = Path.cwd()

PROJECT_DIR = BASE_DIR.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIGURES_DIR = PROJECT_DIR / "figures"


# Scripts to run

py = [
    "check_data.py",
    "clean.py",
    "eda.py",
    "reg.py",
    "gaussian_process.py",
    "ml.py",
]


# Run one Python script

def run_py(name):
    path = BASE_DIR / name

    print(f"\nRunning {name}...")

    subprocess.run(
        [sys.executable, str(path)],
        cwd=BASE_DIR,
        check=True,
    )


# Show tables

def show_table(title, file):
    # Show one table saved by the scripts
    print("\n" + title)

    display(
        pd.read_csv(PROCESSED_DIR / file).round(2)
    )


#  Show figures

def show_figure(title, file):
    # Show one figure saved by the scripts
    print("\n" + title)

    display(
        Image(filename=str(FIGURES_DIR / file))
    )


#  Main function

def main():
    # The main function runs every script of the project

    print("\n" + "=" * 70)
    print("Powerlifting Peak Age Complete Analysis")
    print("=" * 70 + "\n")

    start = time.time()

    # Checking that the 20 raw parts are complete
    print("Checking the raw data...")
    run_py("check_data.py")

    # Cleaning the data
    print("Cleaning the data...")
    run_py("clean.py")

    # Descriptive analysis by age
    print("Descriptive analysis...")
    run_py("eda.py")

    # Polynomial regression with cross-validation and bootstrap
    print("Polynomial regression...")
    run_py("reg.py")

    # Gaussian process
    print("Gaussian process...")
    run_py("gaussian_process.py")

    # Machine learning models
    print("Machine learning models...")
    run_py("ml.py")

    print(
        f"\n{len(py)} scripts ran in "
        f"{(time.time() - start) / 60:.1f} minutes"
    )


    # Results

    print("\n" + "=" * 70)
    print("Main results")
    print("=" * 70)

    # Data
    show_table(
        "Rows kept at each filtering step",
        "filter_log.csv",
    )

    show_figure(
        "Number of performances by age",
        "counts_by_age.png",
    )


    #  Peak age with the 3 methods

    show_figure(
        "Median Dots by age",
        "age_curve_dots.png",
    )

    show_figure(
        "Polynomial regression",
        "regression_peak_age.png",
    )

    show_table(
        "Peak age with the polynomial regression",
        "regression_peak_ages.csv",
    )

    show_table(
        "Gap untested minus tested, polynomial regression",
        "regression_peak_gaps.csv",
    )

    show_figure(
        "Gaussian process",
        "gp_age_curve.png",
    )

    show_table(
        "Gap untested minus tested, Gaussian process",
        "gp_peak_gaps.csv",
    )

    show_table(
        "Peak age with the 3 methods",
        "peak_ages_compare.csv",
    )


    # Machine learning

    show_table(
        "Scores of the 3 models on the test",
        "ml_test_scores.csv",
    )

    show_figure(
        "Predicted total by age for each model",
        "ml_age_curves.png",
    )

    show_table(
        "Peak age with each model",
        "ml_peak_ages.csv",
    )

    show_table(
        "Robustness with the pure federations",
        "ml_robustness_pure_federations.csv",
    )

    show_figure(
        "Importance of the variables",
        "ml_permutation_importance.png",
    )


    #  End

    print("\n" + "=" * 70)
    print("Analysis Done")
    print("=" * 70)

    print("All the figures are in figures/ and all the tables in data/processed/")

    print("=" * 70 + "\n")


# Run the project

if __name__ == "__main__":
    main()

