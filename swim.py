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
print(df.shape)

df["Year_Num"] = df["Year_Num"].str.replace("Year ", "").astype(int)
assert set(df["Year_Num"]) == {1, 2, 3, 4}

# map takes function to run on each row, not number
df["secs"] = df["Best_Time"].map(parse_time)

mismatches = (df["secs"] - df["Best_Time_Sec"]).abs().gt(0.001).sum()
print("parse mismatches:", mismatches)

print("nulls:", df[["Swimmer ID", "Year_Num", "secs"]].isna().sum().sum())

print("duplicate swimmer years:", df.duplicated(["Swimmer ID", "Year_Num"]).sum())

print(df.groupby("Swimmer ID").size().value_counts())

conn = sqlite3.connect("swim.db")

df.to_sql("results", conn, if_exists="replace")

print(pd.read_sql("SELECT COUNT(*) FROM results", conn))

query = """
SELECT
    "Swimmer ID",
    Gender,
    MAX(CASE WHEN Year_Num = 1 THEN secs END) As y1,
    MAX(CASE WHEN Year_Num = 2 THEN secs END) As y2,
    MAX(CASE WHEN Year_Num = 3 THEN secs END) As y3,
    MAX(CASE WHEN Year_Num = 4 THEN secs END) As y4
FROM results
GROUP BY "Swimmer ID", Gender
ORDER BY Gender, "Swimmer ID"
"""

history = pd.read_sql(query, conn)
print(history.shape)
print(history.head())

history["drop4"] = history["y4"] - history["y1"]

print(history.groupby("Gender")["drop4"].agg(["mean", lambda s: (s < 0).sum()]))
