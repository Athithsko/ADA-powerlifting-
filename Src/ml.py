# Written with the help of Claude (Anthropic). 
# We are going to predict the total with 3 models and compare them

# Linear regression as a baseline, then random forest and gradient boosting




import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from tool_box import *



df = pd.read_parquet(PROCESSED_DIR / "opl_clean.parquet")

SEED = 42  # same results every time



# Samples 
# Same ages and years as in Reg, and only 25% of the lifters
# because the random forest is too slow
LIFTER_SHARE = 0.25

d = model_sample(
    df,
    [
        "Name", "Sex", "Testing", "Age", "BodyweightKg",
        "Year", "TotalKg", "Federation",
    ],
)


# Taking a sample of lifters

# I take lifters and not rows so each career stays complete
rng = np.random.default_rng(SEED)

lifters = d["Name"].unique()

keep = rng.choice(
    lifters,
    size=int(len(lifters) * LIFTER_SHARE),
    replace=False,
)

s = d[d["Name"].isin(keep)].reset_index(drop=True)

print(f"Population: {len(d):,} performances, {len(lifters):,} lifters")
print(
    f"Sample:     {len(s):,} performances, "
    f"{len(keep):,} lifters ({LIFTER_SHARE:.0%} of lifters)"
)


# The variables

s["Male"] = (s["Sex"] == "M").astype(int)
s["Tested"] = (s["Testing"] == "Tested").astype(int)

FEATURES = ["Age", "BodyweightKg", "Male", "Tested", "Year"]

X = s[FEATURES].to_numpy(float)
y = s["TotalKg"].to_numpy(float)

groups = s["Name"].astype("category").cat.codes.to_numpy()


# Train and test split by lifter

# The test has only lifters the models have never seen
split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED,
)

train_idx, test_idx = next(split.split(X, y, groups))

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

g_train = groups[train_idx]

print(f"Train: {len(train_idx):,} rows   Test: {len(test_idx):,} rows")


#  Linear regression

def linear_terms(X):
    # Adding the squares and interactions so the curve can bend
    age, bw, male, tested, year = X.T

    a = (age - 30) / 10

    return np.column_stack([
        a,
        a**2,
        bw,
        bw**2,
        male,
        tested,
        year,
        a * male,
        a**2 * male,
        a * tested,
        a**2 * tested,
        bw * male,
        male * tested,
        a * male * tested,
    ])


linear = LinearRegression().fit(
    linear_terms(X_train),
    y_train,
)


# The Random forest and gradient boosting

# Settings chosen by cross-validation on the train
cv = GroupKFold(n_splits=3)


# Training the random forest

rf_search = GridSearchCV(
    RandomForestRegressor(
        n_estimators=100,
        max_samples=0.5,
        n_jobs=-1,
        random_state=SEED,
    ),
    param_grid={
        "max_depth": [12, 20],
        "min_samples_leaf": [20, 100],
    },
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=1,
)

rf_search.fit(X_train, y_train, groups=g_train)

print("Random forest, best settings:", rf_search.best_params_)


# Training the gradient boosting

gb_search = GridSearchCV(
    HistGradientBoostingRegressor(
        max_iter=400,
        random_state=SEED,
    ),
    param_grid={
        "learning_rate": [0.05, 0.1],
        "max_leaf_nodes": [31, 63],
    },
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=1,
)

gb_search.fit(X_train, y_train, groups=g_train)

print("Gradient boosting, best settings:", gb_search.best_params_)


#Results of the cross-validation

cv_results = pd.concat([
    pd.DataFrame(rf_search.cv_results_).assign(model="Random forest"),
    pd.DataFrame(gb_search.cv_results_).assign(model="Gradient boosting"),
])[
    ["model", "params", "mean_test_score", "std_test_score"]
]

cv_results["cv_mae"] = -cv_results["mean_test_score"]

print(
    cv_results[
        ["model", "params", "cv_mae", "std_test_score"]
    ].round(2)
)


# Comparing the 3 models on the test

models = {
    "Linear regression": lambda X: linear.predict(linear_terms(X)),
    "Random forest": rf_search.best_estimator_.predict,
    "Gradient boosting": gb_search.best_estimator_.predict,
}

scores = []

for name, predict in models.items():
    p = predict(X_test)

    scores.append({
        "model": name,
        "MAE_kg": mean_absolute_error(y_test, p),
        "RMSE_kg": np.sqrt(mean_squared_error(y_test, p)),
        "R2": r2_score(y_test, p),
    })

scores = pd.DataFrame(scores)

print(scores.round(3))


# The Peak age with each model

# I put everybody at the same age, from 16 to 65,
# and I take the mean prediction
ages = np.arange(AGE_MIN, AGE_MAX + 1)

# GROUPS (the 4 groups) is in tool_box.py


def partial_dependence_age(predict, g, n=4000):
    # Mean prediction at each age for the group g
    rows = g.sample(
        min(n, len(g)),
        random_state=SEED,
    )[FEATURES].to_numpy(float)

    curve = []

    for a in ages:
        rows_a = rows.copy()
        rows_a[:, 0] = a  # column 0 is the age

        curve.append(predict(rows_a).mean())

    return pd.Series(curve, index=ages)


def summarise(c):
    # Peak and plateau (ages within 1% of the top)
    plateau = c[c >= 0.99 * c.max()].index

    return {
        "peak_age": c.idxmax(),
        "plateau_from": plateau.min(),
        "plateau_to": plateau.max(),
        "total_at_peak": c.max(),
    }


curves = {}
peaks = []

for name, predict in models.items():
    for sex, testing in GROUPS:

        g = s[
            (s["Sex"] == sex)
            & (s["Testing"] == testing)
        ]

        c = partial_dependence_age(predict, g)

        curves[(name, sex, testing)] = c

        peaks.append({
            "model": name,
            "Sex": sex,
            "Testing": testing,
            **summarise(c),
        })

peaks = pd.DataFrame(peaks)

print (peaks.round(1))


# The Gap between untested and tested

peak_table = peaks.pivot_table(
    index=["Sex", "Testing"],
    columns="model",
    values="peak_age",
)

gap_table = (
    peak_table.xs("Untested", level="Testing")
    - peak_table.xs("Tested", level="Testing")
)

print("Peak age gap, untested minus tested (years):")

print(gap_table)


# Errors of the best model

best_name = scores.loc[
    scores["MAE_kg"].idxmin(),
    "model",
]

test = s.iloc[test_idx].copy()

test["pred"] = models[best_name](X_test)
test["abs_error"] = (test["TotalKg"] - test["pred"]).abs()
test["error"] = test["TotalKg"] - test["pred"]

test["age_band"] = pd.cut(
    test["Age"],
    [15, 20, 25, 30, 35, 40, 50, 65],
)

print(f"Error analysis for the best model: {best_name}")


# Errors by group, by age and by federation

print (
    test.groupby(
        ["Sex", "Testing"],
        observed=True,
    )["abs_error"]
    .agg(MAE="mean", n="size")
    .round(1)
)

print (
    test.groupby(
        "age_band",
        observed=True,
    )["abs_error"]
    .agg(MAE="mean", n="size")
    .round(1)
)

fed_err = (
    test.groupby("Federation", observed=True)
    .agg(
        MAE=("abs_error", "mean"),
        mean_error=("error", "mean"),
        n=("error", "size"),
    )
    .query("n >= 300")
    .sort_values("MAE", ascending=False)
)

print(
    "Federations with the largest errors "
    "(at least 300 test performances):"
)

print (fed_err.head(10).round(1))


# Robustness

# Some federations have tested and untested meets,
# so I keep only the 100% tested or 100% untested ones
share_tested = s.groupby(
    "Federation",
    observed=True,
)["Tested"].mean()

pure = share_tested[
    (share_tested == 0) | (share_tested == 1)
].index

sp = s[s["Federation"].isin(pure)]

print(
    f"Pure federations: {len(pure)}, {len(sp):,} performances "
    f"({(sp['Tested'] == 0).sum():,} untested)"
)

gb_pure = HistGradientBoostingRegressor(
    max_iter=400,
    random_state=SEED,
    **gb_search.best_params_,
)

gb_pure.fit(
    sp[FEATURES].to_numpy(float),
    sp["TotalKg"].to_numpy(float),
)

robust = []

for sex, testing in GROUPS:
    g_pure = sp[
        (sp["Sex"] == sex)
        & (sp["Testing"] == testing)
    ]

    c_pure = partial_dependence_age(
        gb_pure.predict,
        g_pure,
    )

    robust.append({
        "Sex": sex,
        "Testing": testing,
        "peak_all_federations": curves[
            ("Gradient boosting", sex, testing)
        ].idxmax(),
        "peak_pure_federations": c_pure.idxmax(),
        "plateau_pure": (
            f"{summarise(c_pure)['plateau_from']}-"
            f"{summarise(c_pure)['plateau_to']}"
        ),
        "n_pure": len(g_pure),
    })

robust = pd.DataFrame(robust)

print (robust)


# Which variables matter the most

# I shuffle one variable and I look how much the error goes up
# The fitted model of each name, so the importance is always computed on the best one
# (for the linear regression, the pipeline adds the squares and interactions itself)
fitted = {
    "Linear regression": make_pipeline(
        FunctionTransformer(linear_terms), LinearRegression()
    ).fit(X_train, y_train),
    "Random forest": rf_search.best_estimator_,
    "Gradient boosting": gb_search.best_estimator_,
}

best_model = fitted[best_name]

rows = np.random.default_rng(SEED).choice(
    len(X_test),
    size=min(20000, len(X_test)),
    replace=False,
)

perm = permutation_importance(
    best_model,
    X_test[rows],
    y_test[rows],
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=SEED,
    n_jobs=1,
)

importance = (
    pd.DataFrame({
        "variable": FEATURES,
        "mae_increase_kg": perm.importances_mean,
        "std_kg": perm.importances_std,
    })
    .sort_values("mae_increase_kg", ascending=False)
    .reset_index(drop=True)
)

print (importance.round(2))


# The Figures

styles = {
    "Linear regression": ":",
    "Random forest": "--",
    "Gradient boosting": "-",
}


# Predicted total by age

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)

for ax, sex in zip(axes, ["M", "F"]):
    for testing, color in COLORS.items():
        for name, ls in styles.items():

            c = curves[(name, sex, testing)]

            ax.plot(
                c.index,
                c.values,
                color=color,
                linestyle=ls,
                label=(
                    f"{testing}, {name}"
                    if sex == "M"
                    else None
                ),
            )

    ax.set_title(SEX_LABEL[sex])
    ax.set_xlabel("Age (years)")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Predicted total (kg), partial dependence")
axes[0].legend(fontsize=7)

fig.tight_layout()
fig.savefig(FIGURES_DIR / "ml_age_curves.png", dpi=150)




#Mean error by age

fig, ax = plt.subplots(figsize=(7, 3.5))

for (sex, testing), g in test.groupby(
    ["Sex", "Testing"],
    observed=True,
):
    e = g.groupby(g["Age"].astype(int))["error"].mean()

    ax.plot(
        e.index,
        e.values,
        label=f"{sex} {testing}",
    )

ax.axhline(0, color="grey", linewidth=0.8)

ax.set_xlabel("Age (years)")
ax.set_ylabel("Mean error (kg, actual - predicted)")
ax.set_title(f"Test errors by age, {best_name}")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(FIGURES_DIR / "ml_errors_by_age.png", dpi=150)




#Importance of the variables

fig, ax = plt.subplots(figsize=(6, 3))

ax.barh(
    importance["variable"][::-1],
    importance["mae_increase_kg"][::-1],
    xerr=importance["std_kg"][::-1],
    color="tab:blue",
)

ax.set_xlabel("Increase in mean absolute error (kg) when shuffled")
ax.set_title(f"Permutation importance, {best_name}")
ax.grid(alpha=0.3, axis="x")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "ml_permutation_importance.png", dpi=150)



# Saving the tables for the report

scores.to_csv(PROCESSED_DIR / "ml_test_scores.csv", index=False)
cv_results.to_csv(PROCESSED_DIR / "ml_cv_results.csv", index=False)
peaks.to_csv(PROCESSED_DIR / "ml_peak_ages.csv", index=False)
fed_err.to_csv(PROCESSED_DIR / "ml_errors_by_federation.csv")
robust.to_csv(
    PROCESSED_DIR / "ml_robustness_pure_federations.csv",
    index=False,
)
importance.to_csv(
    PROCESSED_DIR / "ml_permutation_importance.csv",
    index=False,
)

print("Saved to", PROCESSED_DIR)