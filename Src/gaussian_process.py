

# Gaussian: We are going to find the age of the peak with a Gaussian process

"""
The goal is to find the age of the peak like in Reg but without forcing the curve
to have a shape like the polynomial. The Gaussian process also gives an uncertainty
band around the curve so I can have a confidence interval for the peak age which is good.
"""

# %%
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

from tool_box import *


df = pd.read_parquet(PROCESSED_DIR / "opl_clean.parquet")


# The sample same as in Reg

# 16 to 65 years and since 2000, for the same reasons as in Reg
AGE_MIN, AGE_MAX = 16, 65
YEAR_MIN = 2000

d = df[
    (df["Age"] >= AGE_MIN)
    & (df["Age"] <= AGE_MAX)
    & (df["Year"] >= YEAR_MIN)
]

# Keeping only the columns I need and removing the rows with missing values
d = d[
    ["Name", "Sex", "Testing", "Age", "AgeYears", "Year", "Dots"]
].dropna().copy()


# The 4 groups that I compare

GROUPS = [
    ("M", "Tested"),
    ("M", "Untested"),
    ("F", "Tested"),
    ("F", "Untested"),
]

"""
The ages where I compute the curve, every 0.1 year.
reshape(-1, 1) is because scikit-learn wants a table with one column
and not a list.
"""

AGE_GRID = np.linspace(
    AGE_MIN,
    AGE_MAX,
    491,
).reshape(-1, 1)


# Removing the effect of the year

"""
The performances are better now than before, a 25 year old in 2024 has more Dots than
a 25 year old in 2005 for example. If some ages come more from one period, the curve
would be biased.

So I bring every score back to its 2015 level with the effect of the year found in Reg.
"""

# Loading the results of Reg
reg = pd.read_csv(
    PROCESSED_DIR / "regression_peak_ages.csv"
).set_index(["Sex", "Testing"])

year_effect = reg["dots_change_per_decade"]  # Dots gained per decade for each group

# A score of 2024 loses some points and a score of 2005 gains some
d["Dots_2015"] = (
    d["Dots"]
    - [
        year_effect[(s, t)]
        for s, t in zip(d["Sex"], d["Testing"])
    ] * (d["Year"] - 2015) / 10
)


# One point for each age

"""
A Gaussian process compares every point with every other point, so with 900,000 rows
it is way too heavy.

So I take the mean Dots at each age, it makes about 50 points per group.
"""

bins = (
    d.groupby(
        ["Sex", "Testing", "AgeYears"],
        observed=True,
    )
    .agg(
        mean=("Dots_2015", "mean"),
        sd=("Dots_2015", "std"),
        n_perf=("Dots_2015", "size"),
        n_lifters=("Name", "nunique"),
    )
    .reset_index()
)


"""
The standard error tells how precise each mean is.
I use the number of lifters and not of performances because a lifter with
5 meets at 27 years doesn't give 5 different informations.
"""

bins["se"] = bins["sd"] / np.sqrt(bins["n_lifters"])

# Removing the ages with less than 30 lifters because their mean is not reliable
bins = bins[bins["n_lifters"] >= 30]


# Fitting one Gaussian process per group

def fit_gp(b, seed=42):
    """Fit a Gaussian process on the age means of one group."""

    # X is the age and y the mean Dots
    X = b["AgeYears"].to_numpy(float).reshape(-1, 1)
    y = b["mean"].to_numpy(float)

    """
    The kernel says how much two ages are linked.

    RBF: close ages have close scores. The length_scale is the number of years
    the curve needs to change direction. Then, the model chooses it between 2 and 50.

    C: how much the curve can move up and down.
    """

    kernel = (
        C(1.0, (1e-2, 1e3))
        * RBF(
            length_scale=10.0,
            length_scale_bounds=(2.0, 50.0),
        )
    )

    """
    The noise of each mean. I divide by y.std() because normalize_y=True rescales y,
    so the noise has to be on the same scale, otherwise the curve ignores the points.
    """

    noise = (b["se"].to_numpy() / y.std()) ** 2

    # n_restarts_optimizer=5 because the search can get stuck
    # so it restarts 5 times to avoid this
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=noise,
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=seed,
    )

    return gp.fit(X, y)


# Peak age and confidence intervals

N_DRAWS = 2000  # number of curves drawn for the interval of the peak
SEED = 42       # fixed seed to have the same results every time

ages = AGE_GRID.ravel()

results = []
fits = {}
peak_draws = {}

for key in GROUPS:

    # The age means of this group
    b = bins[
        (bins["Sex"] == key[0])
        & (bins["Testing"] == key[1])
    ]

    gp = fit_gp(b, SEED)

    # The curve and its uncertainty at each age
    mean, std = gp.predict(AGE_GRID, return_std=True)

    """
    I draw 2000 possible curves. They are close where there is a lot of data and
    different where there is not much. The peak of each curve gives 2000 possible peaks.
    """

    draws = gp.sample_y(
        AGE_GRID,
        n_samples=N_DRAWS,
        random_state=SEED,
    )

    peaks = ages[draws.argmax(axis=0)]

    # Keeping the curves and the peaks for the next parts
    fits[key] = (b, mean, std)
    peak_draws[key] = peaks

    """
    Nearly like in Reg

    One row of results for each group:
      peak_age = top of the curve
      ci_low / ci_high = 95% interval with the 2000 peaks
      dots_at_peak_2015 = Dots at the top
      length_scale_years = length_scale chosen by the model
      n_ages = number of age means used
    """

    results.append({
        "Sex": key[0],
        "Testing": key[1],
        "peak_age": ages[mean.argmax()],
        "ci_low": np.percentile(peaks, 2.5),
        "ci_high": np.percentile(peaks, 97.5),
        "dots_at_peak_2015": mean.max(),
        "length_scale_years": gp.kernel_.k2.length_scale,
        "n_ages": len(b),
    })

results = pd.DataFrame(results)

display(results.round(2))


# The gap between untested and tested

# The peak of each group
point = {
    (r.Sex, r.Testing): r.peak_age
    for r in results.itertuples()
}

# Same function as in Reg but with the 2000 curves instead of the bootstrap
gaps = peak_gaps(point, peak_draws)

display(gaps.round(3))


#  Comparing the peaks of EDA, Reg and the Gaussian process

# The peaks of EDA with the Dots
eda = (
    pd.read_csv(PROCESSED_DIR / "peak_ages_descriptive.csv")
    .query("measure == 'Dots'")[["Sex", "Testing", "peak_age"]]
    .rename(columns={"peak_age": "median_curve_03"})
)

# Putting the 3 methods side by side
compare = (
    eda.merge(
        reg["peak_age"].rename("polynomial_04").reset_index(),
        on=["Sex", "Testing"],
    )
    .merge(
        results[["Sex", "Testing", "peak_age"]].rename(
            columns={"peak_age": "gp_05"}
        ),
        on=["Sex", "Testing"],
    )
)

display(compare.round(1))


# The figure

# The points are the age means. The line is the curve and the band is the 95% interval
colors = {
    "Tested": "tab:blue",
    "Untested": "tab:orange",
}

sex_label = {
    "M": "Men",
    "F": "Women",
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

for ax, sex in zip(axes, ["M", "F"]):
    for testing, color in colors.items():

        b, mean, std = fits[(sex, testing)]

        ax.errorbar(
            b["AgeYears"],
            b["mean"],
            yerr=1.96 * b["se"],
            fmt=".",
            color=color,
            alpha=0.4,
            markersize=4,
        )

        ax.plot(ages, mean, color=color, label=testing)

        ax.fill_between(
            ages,
            mean - 1.96 * std,
            mean + 1.96 * std,
            color=color,
            alpha=0.2,
        )

        ax.axvline(
            ages[mean.argmax()],
            color=color,
            linestyle="--",
            linewidth=1,
        )

    ax.set_title(sex_label[sex])
    ax.set_xlabel("Age (years)")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Mean Dots score (2015 level)")
axes[0].legend()

fig.tight_layout()
fig.savefig(FIGURES_DIR / "gp_age_curve.png", dpi=150)

plt.show()


# Saving the tables for the report

results.to_csv(PROCESSED_DIR / "gp_peak_ages.csv", index=False)
gaps.to_csv(PROCESSED_DIR / "gp_peak_gaps.csv", index=False)
compare.to_csv(PROCESSED_DIR / "peak_ages_compare.csv", index=False)

print("Saved to", PROCESSED_DIR)
