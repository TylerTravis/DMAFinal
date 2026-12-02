from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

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

s = reviewed_df["sentiment_score"]
reviewed_df = reviewed_df.copy()
reviewed_df["vader_pred"] = np.where(
    s >= 0.05, "favor", np.where(s <= -0.05, "oppose", "unclear")
)

labels = ["favor", "oppose", "unclear"]
cm = confusion_matrix(
    reviewed_df["nn_stance"], reviewed_df["vader_pred"], labels=labels
)



# checks:
# print("\n--- VADER VS. SUPERVISED STANCE AUDIT (REVIEWED TOP-100) ---")
# print(audit_df.to_string(index=False))

# Time Chart: Daily counts of favor/oppose/unclear comments over 2017

df["day"] = pd.to_datetime(df["date_received"], errors="coerce").dt.date
daily_df = (
    df.dropna(subset=["day", "nn_stance"]).groupby(["day", "nn_stance"])
    .size()
    .unstack(fill_value=0)
)

daily_df.to_csv(OUT_DIR / "daily_stance_timeline.csv")

# Sentiment by Zip Code

df["z5"] = df["zip_code"].str.replace(r"\D", "", regex=True).str[:5].str.zfill(5)
valid_z = df[(df["z5"].str.len() == 5) & df["nn_stance_score"].notna()]


zip_df = (
    valid_z.groupby("z5", as_index=False)
    .agg(
        total_comments=("nn_stance_score", "count"),
        mean_nn_score=("nn_stance_score", "mean"),
        mean_vader_score=("sentiment_score", "mean"),
        pct_favor=("nn_stance", lambda s: (s == "favor").mean()),
        pct_oppose=("nn_stance", lambda s: (s == "oppose").mean())
    )
    .sort_values("total_comments", ascending=False)
)

zip_df.to_csv(OUT_DIR / "sentiment_by_zip.csv", index=False)











