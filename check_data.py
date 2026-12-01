import pandas as pd
from pathlib import Path

FILE_PATH =  "data/fcc_combined_features.csv"
df = pd.read_csv(FILE_PATH, nrows=5)
print("Columns:", df.columns.tolist())
print(df.head(2))
row_count = sum(1 for _ in open(FILE_PATH, encoding="utf-8", errors="ignore")) - 1
print(f"Total rows: {row_count:,}")
