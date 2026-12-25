# Written with Claude (Anthropic). I asked for the polynomial regression, the cross-validation and the bootstrap
# We are going to find the age of the peak with a polynomial regression

"""
The goal is to find at what age men and women reach their best Dots, in tested and
untested competition with a confidence interval. After I check if the gap between tested
and untested is real or if it's just chance.

I take the sample. Then, I choose the degree of the polynomial with cross-validation
and finally I find the peak and I use a bootstrap for the intervals.
"""


import numpy as np
import matplotlib.pyplot as plt

from tool_box import *


#loading the clean data

df = pd.read_parquet(PROCESSED_DIR / "opl_clean.parquet")


#The sample

# 16 to 65 years and since 2000, the reasons are in tool_box.py
d = model_sample(df, ["Name", "Sex", "Testing", "Age", "Year", "Dots"])

print(
    f"Regression sample: {len(d):,} performances, "
    f"{d['Name'].nunique():,} lifters"
)


# The 4 groups that I compare (GROUPS is in tool_box.py)

groups = {
    k: g
    for k, g in d.groupby(["Sex", "Testing"], observed=True)
}

# The ages where I look for the top of the curve, every 0.1 year
AGE_GRID = np.linspace(AGE_MIN, AGE_MAX, 491)


# The model

"""
Dots = polynomial of the age + the year

The polynomial is there so the curve can go up, then have a peak and go down.
The year is there because the performances are better now than before.

I rescale the age and the year because otherwise the numbers become too big with the powers.
"""


def design(age, year, degree):
    # Create the columns of the model: 1, age, age^2, ... and the year
    a = (np.asarray(age, float) - 40) / 25
    t = (np.asarray(year, float) - 2015) / 10

    return np.column_stack(
        [a**k for k in range(degree + 1)] + [t]
    )


def fit(X, y, w=None):
    """Least squares. w is the number of times a row counts,
    I use it for the bootstrap.
    """

    if w is not None:
        keep = w > 0
        sw = np.sqrt(w[keep])
        X, y = X[keep] * sw[:, None], y[keep] * sw

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    return beta


def curve(beta, degree, year=2015):
    # Dots given by the model at each age, for one year
    return (
        design(AGE_GRID, np.full_like(AGE_GRID, year), degree)
        @ beta
    )


def peak_age(beta, degree):
    # Age where the curve is the highest
    return AGE_GRID[np.argmax(curve(beta, degree))]


def lifter_codes(g):
    # Giving a number to each lifter, I need it to split and resample by lifter
    return g["Name"].astype("category").cat.codes.to_numpy()


#  Choosing the degree with cross-validation

"""
A parabola is too simple and a degree too high follows the noise.

So I test the degrees 2 to 8 with 5 folds. Each lifter is only in one fold,
so the model is always tested on lifters it has never seen.

I keep the smallest degree which is almost as good as the best one in every group.
"""

DEGREES = range(2, 9)

rng = np.random.default_rng(42)  # fixed seed to have the same results every time

cv_rows = []

for key in GROUPS:
    g = groups[key]

    y = g["Dots"].to_numpy(float)
    codes = lifter_codes(g)

    fold = rng.integers(0, 5, codes.max() + 1)[codes]

    for p in DEGREES:
        X = design(g["Age"], g["Year"], p)

        sse = 0.0  # sum of the squared errors on the test folds

        for k in range(5):
            train = fold != k

            beta = fit(X[train], y[train])

            sse += ((y[~train] - X[~train] @ beta) ** 2).sum()

        cv_rows.append({
            "Sex": key[0],
            "Testing": key[1],
            "degree": p,
            "cv_rmse": np.sqrt(sse / len(y)),
        })

cv = pd.DataFrame(cv_rows)

cv_table = cv.pivot_table(
    index="degree",
    columns=["Sex", "Testing"],
    values="cv_rmse",
)

print (cv_table.round(3))


#  Smallest degree with an error within 0.1% of the best one, in every group

best = cv.groupby(
    ["Sex", "Testing"]
)["cv_rmse"].transform("min")

cv["close_to_best"] = cv["cv_rmse"] <= best * 1.001

DEGREE = int(
    cv.groupby("degree")["close_to_best"]
    .all()
    .loc[lambda s: s]
    .index.min()
)

print(f"Chosen degree: {DEGREE}")


# Peak age and bootstrap

"""
I take lifters randomly, some twice, some not at all for example.
I fit the model again and I keep the peak.

I do it 200 times and the 2.5% and 97.5% of these 200 peaks give the 95% interval.

I take lifters and not rows because the same lifter is in several meets.
"""

B = 200  # number of bootstrap draws

results = []
boot = {}
betas = {}

for key in GROUPS:
    g = groups[key]

    X = design(g["Age"], g["Year"], DEGREE)
    y = g["Dots"].to_numpy(float)

    beta = fit(X, y)  # the model on the real data
    betas[key] = beta

    codes = lifter_codes(g)
    n_lifters = codes.max() + 1

    peaks = np.empty(B)

    for b in range(B):
        # How many times each lifter is drawn in this bootstrap sample
        draws = np.bincount(
            rng.integers(0, n_lifters, n_lifters),
            minlength=n_lifters,
        )

        peaks[b] = peak_age(
            fit(X, y, w=draws[codes].astype(float)),
            DEGREE,
        )

    boot[key] = peaks

    """
    One row of results for each group:
      ci_low / ci_high = 95% interval of the peak age
      dots_at_peak_2015= Dots at the top for the year 2015
      dots_change_per_decade = Dots gained per decade. I use it in Gaussian process
    """

    results.append({
        "Sex": key[0],
        "Testing": key[1],
        "peak_age": peak_age(beta, DEGREE),
        "ci_low": np.percentile(peaks, 2.5),
        "ci_high": np.percentile(peaks, 97.5),
        "dots_at_peak_2015": curve(beta, DEGREE).max(),
        "dots_change_per_decade": beta[-1],
        "n_performances": len(g),
        "n_lifters": n_lifters,
    })

    print(f"{key[0]} {key[1]}: done")

results = pd.DataFrame(results)

print (results.round(2))


#  The gap between untested and tested

# If the interval doesn't contain 0, the gap is not just chance
point = {
    key: peak_age(betas[key], DEGREE)
    for key in GROUPS
}

gaps = peak_gaps(point, boot)

print (gaps.round(2))


#  Robustness

# Checking if the peak changes a lot when I change the degree
robust = pd.DataFrame(
    {
        f"{s} {t}": [
            peak_age(
                fit(
                    design(groups[(s, t)]["Age"], groups[(s, t)]["Year"], p),
                    groups[(s, t)]["Dots"].to_numpy(float),
                ),
                p,
            )
            for p in DEGREES
        ]
        for s, t in GROUPS
    },
    index=pd.Index(list(DEGREES), name="degree"),
)

print (robust.round(1))


# Checking the rows that are there twice

"""
A lifter who enters two divisions at the same meet, Open and Masters for example,
has two rows with the same total. So I fit the model again without these repeated
rows, to check that they don't change the peaks.
"""

# Two rows are the same performance when all these columns are the same
same = [
    "Name", "Sex", "Testing", "Date", "Federation",
    "MeetCountry", "TotalKg", "BodyweightKg",
]

repeated = df.duplicated(same)

print(f"Repeated rows: {repeated.sum():,} ({repeated.mean():.1%} of the clean data)")

# The same sample as before but each performance is there only once
once = model_sample(
    df[~repeated],
    ["Name", "Sex", "Testing", "Age", "Year", "Dots"],
)

no_repeats = []

for key in GROUPS:
    g = once[(once["Sex"] == key[0]) & (once["Testing"] == key[1])]

    beta = fit(
        design(g["Age"], g["Year"], DEGREE),
        g["Dots"].to_numpy(float),
    )

    no_repeats.append({
        "Sex": key[0],
        "Testing": key[1],
        "peak_all_rows": point[key],
        "peak_no_repeats": peak_age(beta, DEGREE),
        "n_no_repeats": len(g),
    })

no_repeats = pd.DataFrame(no_repeats)

print (no_repeats.round(1))


# The figure

"""
The points are the mean Dots at each age.
The line is the model with the chosen degree.
The dotted line is the parabola to compare and the dashed line is the peak.
"""

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

for ax, sex in zip(axes, ["M", "F"]):
    for testing, color in COLORS.items():
        g = groups[(sex, testing)]

        year_mean = g["Year"].mean()

        means = g.groupby(
            g["Age"].astype(int)
        )["Dots"].mean()

        ax.scatter(
            means.index,
            means.values,
            s=8,
            color=color,
            alpha=0.5,
        )

        ax.plot(
            AGE_GRID,
            curve(betas[(sex, testing)], DEGREE, year_mean),
            color=color,
            label=f"{testing} (degree {DEGREE})",
        )

        beta2 = fit(
            design(g["Age"], g["Year"], 2),
            g["Dots"].to_numpy(float),
        )

        ax.plot(
            AGE_GRID,
            curve(beta2, 2, year_mean),
            color=color,
            linestyle=":",
            linewidth=1,
            label=f"{testing} (parabola)",
        )

        ax.axvline(
            peak_age(betas[(sex, testing)], DEGREE),
            color=color,
            linestyle="--",
            linewidth=1,
        )

    ax.set_title(SEX_LABEL[sex])
    ax.set_xlabel("Age (years)")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean Dots score")
axes[0].legend(fontsize=8)

fig.tight_layout()
fig.savefig(FIGURES_DIR / "regression_peak_age.png", dpi=150)




#Saving the tables for the report

cv_table.to_csv(PROCESSED_DIR / "regression_cv.csv")
results.to_csv(PROCESSED_DIR / "regression_peak_ages.csv", index=False)
gaps.to_csv(PROCESSED_DIR / "regression_peak_gaps.csv", index=False)
robust.to_csv(PROCESSED_DIR / "regression_peak_by_degree.csv")
no_repeats.to_csv(PROCESSED_DIR / "regression_no_repeats.csv", index=False)

print("Saved to", PROCESSED_DIR)