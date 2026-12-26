# Written with the help of Claude (Anthropic).
# It's a module where I put the tools that I'll use in all the scripts

from pathlib import Path
import re

import numpy as np
import pandas as pd


# Project folder so it will work on any computer
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"

# The OpenPowerlifting export of 31 October 2026 is stored as 20 files because the raw CSV is too big for GitHub.
N_PARTS = 20

# I keep only the columns that I need
COLUMNS = [
    "Name", "Sex", "Event", "Equipment", "Age", "AgeClass", "Division",
    "BodyweightKg", "TotalKg", "Place", "Dots", "Tested", "Federation",
    "MeetCountry", "Date",
]

DTYPES = {
    "Name": "string", "Sex": "category", "Event": "category",
    "Equipment": "category", "Age": "float32", "AgeClass": "category",
    "Division": "string", "BodyweightKg": "float32", "TotalKg": "float32",
    "Place": "string", "Dots": "float32", "Tested": "category",
    "Federation": "category", "MeetCountry": "category", "Date": "string",
}

# It's for the Texas high-school federations.
# They have only teenagers from one state.
HIGH_SCHOOL_FEDERATIONS = {"THSPA", "THSWPA"}

# It's for when the lifter has no valid total.
# It's more easy for me then.
INVALID_PLACES = {"DQ", "DD", "NS"}


# Functions to find and check the raw files

def part_number(path):
    """It's extract the number of the file.
    So when it will be powerlifting_part07.csv it gives 7.
    It is easier for me and it makes it more clear.
    """
    match = re.search(r"_part(\d+)", Path(path).name)
    return int(match.group(1))


def find_raw_parts():
    """I use this to find if there are files which are in double
    and if there is missing one.
    """
    parts = sorted(RAW_DIR.glob("powerlifting_part*.csv"), key=part_number)

    if not parts:
        raise FileNotFoundError(f"No CSV parts in {RAW_DIR}.")

    numbers = [part_number(p) for p in parts]
    duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
    missing = sorted(set(range(1, N_PARTS + 1)) - set(numbers))

    if duplicates:
        raise ValueError(f"Parts present twice in {RAW_DIR}: {duplicates}")

    if missing:
        raise ValueError(f"Missing parts in {RAW_DIR}: {missing}")

    return parts


# Data cleaning functions

def _apply_filters(chunk, log):
    """It apply the cleaning filters one by one."""

    steps = [
        ("Full power (SBD)", lambda d: d["Event"] == "SBD"),
        ("Raw equipment", lambda d: d["Equipment"] == "Raw"),
        ("Valid result (no DQ/DD/NS)", lambda d: ~d["Place"].isin(INVALID_PLACES)),
        ("Total recorded", lambda d: d["TotalKg"].notna() & (d["TotalKg"] > 0)),
        ("Age recorded", lambda d: d["Age"].notna()),
        ("Bodyweight recorded", lambda d: d["BodyweightKg"].notna()),
        ("Sex is M or F", lambda d: d["Sex"].isin(["M", "F"])),
        (
            "Not a Texas high-school federation",
            lambda d: ~d["Federation"].isin(HIGH_SCHOOL_FEDERATIONS),
        ),
    ]

    log["All rows"] = log.get("All rows", 0) + len(chunk)

    for label, condition in steps:
        mask = condition(chunk)
        chunk = chunk[mask.fillna(False).to_numpy()]
        log[label] = log.get(label, 0) + len(chunk)

    return chunk


def load_clean(csv_paths):
    """I use this to make the initial dataset more clear.
    It apply the filter that we have used.
    """

    log = {}
    kept = []

    for path in csv_paths:
        part = pd.read_csv(
            path,
            usecols=COLUMNS,
            dtype=DTYPES,
            low_memory=False,
        )

        kept.append(_apply_filters(part, log))
        print(f"{path.name}: {len(part):,} rows read, {len(kept[-1]):,} kept")

    df = pd.concat(kept, ignore_index=True)

    # Rebuild categories after concatenation (parts can have different ones).
    for col in [
        "Sex", "Event", "Equipment", "AgeClass",
        "Tested", "Federation", "MeetCountry",
    ]:
        df[col] = df[col].astype("string").astype("category")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Year"] = df["Date"].dt.year.astype("Int16")

    # Approximate ages are written as x.5; flooring gives whole-year bins.
    df["AgeYears"] = df["Age"].astype(float).floordiv(1).astype("Int16")

    # Tested is "Yes" for drug-tested meets and empty otherwise.
    is_tested = (
        df["Tested"].astype("string").eq("Yes").fillna(False).astype(bool)
    )

    df["Testing"] = pd.Categorical(
        is_tested.map({True: "Tested", False: "Untested"}),
        categories=["Tested", "Untested"],
    )

    filter_log = pd.DataFrame({
        "step": list(log.keys()),
        "rows_remaining": list(log.values()),
    })

    filter_log["rows_removed"] = (
        filter_log["rows_remaining"].shift(1)
        - filter_log["rows_remaining"]
    ).fillna(0).astype(int)

    return df, filter_log


# The sample used in reg, gaussian_process and ml

"""
I keep 16 to 65 years because after 65 there are not that many untested lifters
and only since 2000 because before it was another era of powerlifting.
"""

AGE_MIN, AGE_MAX = 16, 65
YEAR_MIN = 2000

# The 4 groups that I compare
GROUPS = [
    ("M", "Tested"),
    ("M", "Untested"),
    ("F", "Tested"),
    ("F", "Untested"),
]

# The colours and the names of the figures
COLORS = {
    "Tested": "tab:blue",
    "Untested": "tab:orange",
}

SEX_LABEL = {
    "M": "Men",
    "F": "Women",
}


def model_sample(df, columns):
    """The performances from 16 to 65 years and since 2000,
    with only the columns I need and no missing values.
    """
    d = df[
        (df["Age"] >= AGE_MIN)
        & (df["Age"] <= AGE_MAX)
        & (df["Year"] >= YEAR_MIN)
    ]

    return d[columns].dropna().copy()


# Analysis functions

def age_curve(df, value="TotalKg", min_n=200, age_range=(14, 75)):
    """The Median of Value by year of age for each sex x testing group."""

    d = df[
        (df["AgeYears"] >= age_range[0])
        & (df["AgeYears"] <= age_range[1])
    ]

    curve = (
        d.groupby(["Sex", "Testing", "AgeYears"], observed=True)[value]
        .agg(median="median", n="size")
        .reset_index()
    )

    return curve[curve["n"] >= min_n].reset_index(drop=True)


def peak_ages(curve):
    """It calculs the peak."""

    idx = curve.groupby(
        ["Sex", "Testing"], observed=True
    )["median"].idxmax()

    return curve.loc[
        idx, ["Sex", "Testing", "AgeYears", "median", "n"]
    ].reset_index(drop=True)


def peak_gaps(point, draws):
    """The gap untested minus tested for each sex, with a 95% interval.
    point gives the peak of each group and draws gives the peaks of the bootstrap
    or of the Gaussian process.prob_untested_later is the share of draws where the untested peak is later
    than the tested peak.
    """

    rows = []

    for sex in ["M", "F"]:
        diff = draws[(sex, "Untested")] - draws[(sex, "Tested")]

        rows.append({
            "Sex": sex,
            "gap_untested_minus_tested": (
                point[(sex, "Untested")] - point[(sex, "Tested")]
            ),
            "ci_low": np.percentile(diff, 2.5),
            "ci_high": np.percentile(diff, 97.5),
            "prob_untested_later": (diff > 0).mean(),
        })

    return pd.DataFrame(rows)