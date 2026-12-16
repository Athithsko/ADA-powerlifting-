#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Check the data

#It will me if every part is here and to show me how many rows are there 
get_ipython().run_line_magic('run', '/files/Project/Tool_Box.ipynb')
parts = find_raw_parts()
print(f"{len(parts)} parts found")


header = pd.read_csv(parts[0], nrows=0).columns.tolist()
total = 0
for p in parts:
    assert pd.read_csv(p, nrows=0).columns.tolist() == header, p.name
    with open(p, "rb") as f:
        n = sum(1 for _ in f) - 1
    total += n
    print(f"{p.name}: {p.stat().st_size / 1e6:.0f} MB, {n:,} rows")
print(f"{len(header)} columns, {total:,} rows in total")


# In[ ]:




