from pathlib import Path
import numpy as np
import pandas as pd

CSV_PATH =  "data/fcc_cleaned.csv"
OUT_DIR = Path("fcc_outputs")
OUT_DIR.mkdir(exist_ok=True)


use_cols = ["date_received", "state", "zip_code", "county", "winning_party",
    "median_household_income", "county_median_zip_income",
    "county_unique_comments", "county_unique_comment_share",
    "sentiment_score", "comment_length",
    "nn_stance", "nn_stance_score", "stance_source"
]

county_acc = {} #key: (state, county), value: updating sums/counts for each county
zip_acc = {} #key: zip code, value: updating sums/counts for each zip code
bracket_acc = {} #key: income bracket label, value: updating sums/counts per bracket
daily_acc = {} #key: date, value: daily count of favor/oppose/unclear comments

#makes sure stray/corrupted entries become NaN via coercing
num_cols = [
    "median_household_income", "county_median_zip_income", "county_unique_comments",
    "county_unique_comment_share", "sentiment_score", "comment_length", "nn_stance_score"
]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# normalize string columns to help with merging
df["state"] = df["state"].str.strip().str.upper() # Los Angeles --> los angeles 
df["county"] = df["county"].str.strip().str.lower() #Alameda --> alameda
df["nn_stance"] = df["nn_stance"].str.strip().str.lower()
df["stance_source"] = df["stance_source"].str.strip().str.lower()

# auditing vader --> checking how well Vader does in comparison with our reviewed labels

reviewed_df = df[df["stance_source"] == "reviewed"].dropna(
    subset=["nn_stance", "nn_stance_score", "sentiment_score"]
)

audit_df = reviewed_df.groupby("nn_stance", as_index=False).agg(
    comment_counts=("nn_stance_score", "count"),
    mean_nn_stance_score=("nn_stance_score", "mean"),
    mean_vader_score=("sentiment_score", "mean"),
)

audit_df.to_csv(OUT_DIR / "vader_vs_stance_audit.csv", index=False)
# checks:
# print("\n--- VADER VS. SUPERVISED STANCE AUDIT (REVIEWED TOP-100) ---")
# print(audit_df.to_string(index=False))










