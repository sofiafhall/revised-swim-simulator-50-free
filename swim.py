import pandas as pd
import numpy as np
import sqlite3

def parse_time(t):
    t = str(t) # forces text even when pandas reads as a number
    
    # if over a minute (not applicable for 50 free) it converts from minutes to secs
    if ":" in t:
        mins, secs = t.split(":") # splitting
        return int(mins) * 60 + float(secs) # converting
    return float(t)

# testing 
assert parse_time("1:02.45") == 62.45
assert parse_time("21.15") == 21.15

women = pd.read_csv("data/women.csv")
men = pd.read_csv("data/men.csv")
df = pd.concat([women, men], ignore_index=True)

df["Year_Num"] = df["Year_Num"].str.replace("Year ", "").astype(int)
assert set(df["Year_Num"]) == {1, 2, 3, 4}

# map takes function to run on each row, not number
df["secs"] = df["Best_Time"].map(parse_time)

mismatches = (df["secs"] - df["Best_Time_Sec"]).abs().gt(0.001).sum()
assert mismatches == 0

assert df[["Swimmer ID", "Year_Num", "secs"]].isna().sum().sum() == 0
assert df.duplicated(["Swimmer ID", "Year_Num"]).sum() == 0

assert (df.groupby("Swimmer ID").size() == 4).all()

conn = sqlite3.connect("swim.db")

df.to_sql("results", conn, if_exists="replace")

query = """
SELECT
    "Swimmer ID",
    Gender,
    Name,
    MAX(CASE WHEN Year_Num = 1 THEN secs END) As y1,
    MAX(CASE WHEN Year_Num = 2 THEN secs END) As y2,
    MAX(CASE WHEN Year_Num = 3 THEN secs END) As y3,
    MAX(CASE WHEN Year_Num = 4 THEN secs END) As y4
FROM results
GROUP BY "Swimmer ID", Gender, Name
ORDER BY Gender, "Swimmer ID"
"""

history = pd.read_sql(query, conn)

history["drop4"] = history["y4"] - history["y1"]

changes = []
for Year_Num, row in history.iterrows():
    for a, b in [("y1", "y2"), ("y2", "y3"), ("y3", "y4")]:
        changes.append(row[b] / row[a] - 1)

changes = np.array(changes)
mu, sigma = changes.mean(), changes.std()

rng = np.random.default_rng(42)

def predict(last_time, n=10000):
    pct = rng.normal(mu, sigma, n)        # 10,000 random % changes
    sims = last_time * (1 + pct)          # apply each to the swimmer's last time
    return np.percentile(sims, [10, 50, 90])

train = []
for _, row in history.iterrows():
    for a, b in [("y1", "y2"), ("y2", "y3")]:
        train.append(row[b] / row[a] - 1)
train = np.array(train)
mu_t, sigma_t = train.mean(), train.std()

inside = 0
widths = []
for _, row in history.iterrows():
    pct = rng.normal(mu_t, sigma_t, 10000)
    sims = row["y3"] * (1 + pct)
    lo, hi = np.percentile(sims, [10, 90])
    widths.append(hi - lo)
    if lo <= row["y4"] <= hi:
        inside += 1

n_swimmers = len(history)
per_gender = n_swimmers // 2

print("=" * 60)
print("        50 FREE SWIM TIME PREDICTOR")
print("=" * 60)
print(f"Trained on {n_swimmers} NCAA Division I swimmers — the top {per_gender} women")
print(f"and top {per_gender} men in the 50-yard freestyle — using each swimmer's")
print(f"best time over the past 4 seasons ({len(df)} results).")
print(f"Validated with: {100*inside/n_swimmers:.0f}% of real fourth year times")
print("landed inside the predicted range.\n")

for g, label in [("F", "TOP 5 WOMEN"), ("M", "TOP 5 MEN")]:
    top = history[history["Gender"] == g].nsmallest(5, "y4")
    print(label + " (fastest Year 4)")
    for _, r in top.iterrows():
        print(f"  {r['Name']:<28} {r['y1']:.2f}  {r['y2']:.2f}  {r['y3']:.2f}  {r['y4']:.2f}")
    print()

print("Enter your best 50 free each season (seconds and hundreths, e.g. 24.85)")
y1 = parse_time(input("  Year 1: "))
y2 = parse_time(input("  Year 2: "))
y3 = parse_time(input("  Year 3: "))

my_mu = np.mean([y2 / y1 - 1, y3 / y2 - 1])
sims = y3 * (1 + rng.normal(my_mu, sigma, 10000))
lo, mid, hi = np.percentile(sims, [10, 50, 90])
print(f"\nPredicted Year 4: {lo:.2f} – {hi:.2f}  (most likely around {mid:.2f})")
