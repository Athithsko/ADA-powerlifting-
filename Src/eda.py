# First look: the performance by age


import matplotlib.pyplot as plt

from tool_box import *


# Load the clean data

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PROCESSED_DIR / "opl_clean.parquet")

print(f"{len(df):,} performances")


# The number of performances by age

fig, ax = plt.subplots(figsize=(9, 4))

counts = (
    df[(df["AgeYears"] >= 10) & (df["AgeYears"] <= 85)]
    .groupby(["AgeYears", "Sex"], observed=True)
    .size()
    .unstack()
)

counts.plot(ax=ax)

ax.set_xlabel("Age (years)")
ax.set_ylabel("Performances")
ax.set_title("Number of performances by age")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "counts_by_age.png", dpi=150)




# The median curves by age, men and women, tested and untested


def plot_curve(curve, ylabel, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

    for ax, sex in zip(axes, ["M", "F"]):
        for testing, color in COLORS.items():
            g = curve[
                (curve["Sex"] == sex)
                & (curve["Testing"] == testing)
            ]

            ax.plot(g["AgeYears"], g["median"], color=color, label=testing)

        ax.set_title(SEX_LABEL[sex])
        ax.set_xlabel("Age (years)")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel(ylabel)
    axes[0].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)

    


# Raw total (kg)

curve_total = age_curve(df, "TotalKg")

plot_curve(
    curve_total,
    "Median total (kg)",
    "age_curve_total.png",
)


# Dots (total which is adjusted for bodyweight and sex)

curve_dots = age_curve(df, "Dots")

plot_curve(
    curve_dots,
    "Median Dots score",
    "age_curve_dots.png",
)


# The median Dots curve on the same sample as Reg, the Gaussian process and ML
# (16 to 65 years, since 2000), to compare the peaks of the 3 methods
sample = model_sample(df, ["Sex", "Testing", "AgeYears", "Dots"])
curve_dots_sample = age_curve(sample, "Dots", age_range=(AGE_MIN, AGE_MAX))


# Age where is the peak of the median curve (descriptive, cross-section)

peaks = pd.concat([
    peak_ages(curve_total).assign(measure="TotalKg"),
    peak_ages(curve_dots).assign(measure="Dots"),
    peak_ages(curve_dots_sample).assign(measure="Dots, 16-65 since 2000"),
]).rename(columns={
    "AgeYears": "peak_age",
    "median": "median_at_peak",
    "n": "n_at_peak",
})

peaks.to_csv(PROCESSED_DIR / "peak_ages_descriptive.csv", index=False)

print(peaks)