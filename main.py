#!/usr/bin/env python
# coding: utf-8

# In[4]:


# Main: It runs all the notebooks of the project in the right order and shows the main results

import os
import time

import pandas as pd
import nbformat
from nbclient import NotebookClient
from IPython.display import display, Image

# Get the directory of the project
# On Nuvolos the kernel starts in /files and not in the Project folder
BASE_DIR = os.getcwd()
if not os.path.exists(os.path.join(BASE_DIR, "Check_Data.ipynb")):
    BASE_DIR = os.path.join(BASE_DIR, "Project")

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

# The notebooks of the project in the order they have to run
NOTEBOOKS = [
    "Check_Data.ipynb",
    "Clean.ipynb",
    "Eda.ipynb",
    "Reg.ipynb",
    "Gaussian process .ipynb",
    "ML.ipynb",
]


def run_notebook(name):
    # Run one notebook in a new kernel and save the outputs in it
    path = os.path.join(BASE_DIR, name)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                            resources={"metadata": {"path": BASE_DIR}})
    try:
        client.execute()
    finally:
        # Save the outputs even if the notebook fails, to see where it stopped
        nbformat.write(nb, path)


def show_table(title, file):
    # Show one table saved by the notebooks
    print("\n" + title)
    display(pd.read_csv(os.path.join(PROCESSED_DIR, file)).round(2))


def show_figure(title, file):
    # Show one figure saved by the notebooks
    print("\n" + title)
    display(Image(filename=os.path.join(FIGURES_DIR, file)))


def main():
    # Main orchestrator function that runs every notebook of the project

    print("\n" + "=" * 70)
    print("Powerlifting Peak Age Complete Analysis")
    print("=" * 70 + "\n")

    start = time.time()

    # Checking that the 20 raw parts are complete
    print("Checking the raw data...")
    run_notebook("Check_Data.ipynb")

    # Cleaning the data
    print("Cleaning the data...")
    run_notebook("Clean.ipynb")

    # Descriptive analysis by age
    print("Descriptive analysis...")
    run_notebook("Eda.ipynb")

    # Polynomial regression with cross-validation and bootstrap
    print("Polynomial regression...")
    run_notebook("Reg.ipynb")

    # Gaussian process
    print("Gaussian process...")
    run_notebook("Gaussian process .ipynb")

    # Machine learning models
    print("Machine learning models...")
    run_notebook("ML.ipynb")

    print(f"\n{len(NOTEBOOKS)} notebooks ran in {(time.time() - start) / 60:.1f} minutes")

    # Results
    print("\n" + "=" * 70)
    print("Main results")
    print("=" * 70)

    # Data
    show_table("Rows kept at each filtering step", "filter_log.csv")
    show_figure("Number of performances by age", "counts_by_age.png")

    # Peak age with the 3 methods
    show_figure("Median Dots by age", "age_curve_dots.png")
    show_figure("Polynomial regression", "regression_peak_age.png")
    show_table("Peak age with the polynomial regression", "regression_peak_ages.csv")
    show_table("Gap untested minus tested, polynomial regression", "regression_peak_gaps.csv")
    show_figure("Gaussian process", "gp_age_curve.png")
    show_table("Gap untested minus tested, Gaussian process", "gp_peak_gaps.csv")
    show_table("Peak age with the 3 methods", "peak_ages_compare.csv")

    # Machine learning
    show_table("Scores of the 3 models on the test", "ml_test_scores.csv")
    show_figure("Predicted total by age for each model", "ml_age_curves.png")
    show_table("Peak age with each model", "ml_peak_ages.csv")
    show_table("Robustness with the pure federations", "ml_robustness_pure_federations.csv")
    show_figure("Importance of the variables", "ml_permutation_importance.png")

    # Summary
    print("\n" + "=" * 70)
    print("Analysis Done")
    print("=" * 70)
    print("All the figures are in figures/ and all the tables in data/processed/")
    print("=" * 70 + "\n")


main()


# In[ ]:




