#!/usr/bin/env python
# coding: utf-8

# In[1]:


# 2)  Clean: Filter the raw data and save the clean dataset
"""
The goal is to go from the 4,059,940 raw performances to the ones that can answer the
question, and save them for the next notebooks. The filtering is done by load_clean and _apply_filters in Tool_Box.
This notebook calls them, checks the results and show it. And finally I save them.
The Filters:
  1. Full power (SBD): squat + bench + deadlift, so totals are comparable
  2. Raw equipment: no supportive suits or knee wraps
  3. Valid result: no DQ (disqualified), DD (failed doping test), NS (no-show)
  4. Total recorded
  5. Age recorded
  6. Bodyweight recorded
  7. Sex M or F (the Mx category is too small)
  8. Not a Texas high-school federation (THSPA, THSWPA) because they consists of teenage athlete from
  one state and it can biased the process 
"""

# Load the shared settings and functions 
get_ipython().run_line_magic('run', '/files/Project/Tool_Box.ipynb')


# 1. Read and filter the 20 parts


parts = find_raw_parts()
df, filter_log = load_clean(parts)


# 2. Rows kept at each filtering step

# I will put this table in the data section of the paper
display(filter_log)


# 3. Overview of the clean data


print(f"{len(df):,} performances, {df['Name'].nunique():,} lifters")
print(f"Memory: {df.memory_usage(deep=True).sum() / 1e6:.0f} MB")
display(df.head())


# 4. Basic statistics

#This shows mean, spread, minimum, quartiles and maximum of the four numeric variables
display(df[["Age", "BodyweightKg", "TotalKg", "Dots"]].describe().round(1))


# 5. Men/women and  tested/untested


display(pd.crosstab(df["Sex"], df["Testing"], margins=True))


# 6. Extreme values worth checking by hand

''' It will be useful for me after '''
print("Ages below 10:", (df["Age"] < 10).sum())
print("Ages above 85:", (df["Age"] > 85).sum())
print("Bodyweight below 30 kg:", (df["BodyweightKg"] < 30).sum())
print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())


# 7. Save for the next notebooks

# It would be useful for the next notebook or .py 


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
df.to_parquet(PROCESSED_DIR / "opl_clean.parquet", index=False)
filter_log.to_csv(PROCESSED_DIR / "filter_log.csv", index=False)
print("Saved to", PROCESSED_DIR)


# In[ ]:




