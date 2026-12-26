# Written with the help of  Claude (Anthropic). 



# Check the data

# It will tell me if every part is here and show me how many rows there are
#It's easier to import like this compare to the scripts 
from tool_box import *

# Check the 20 parts

parts = find_raw_parts()
print(f"{len(parts)} parts found")


# Check that all files have the same columns

header = pd.read_csv(parts[0], nrows=0).columns.tolist()

total = 0

for p in parts:
    assert pd.read_csv(p, nrows=0).columns.tolist() == header, p.name

    with open(p, "rb") as f:
        n = sum(1 for _ in f) - 1

    total += n

    print(f"{p.name}: {p.stat().st_size / 1e6:.0f} MB, {n:,} rows")


# Total number of rows

print(f"{len(header)} columns, {total:,} rows in total")


# The full export has 42 columns and 4,059,940 rows
assert len(header) == 42 and total == 4_059_940
