import pandas as pd
import numpy as np
import sqlite3

women = pd.read_csv("data/women.csv")
men = pd.read_csv("data/men.csv")

df = pd.concat([women, men], ignore_index=True)

print(df.shape)