from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ZIP_PATH =  Path("data/fcc_cleaned.zip")
OUT_DIR = Path("fcc_outputs")
OUT_DIR.mkdir(exist_ok=True)

# removed some columns to reduce memory usage and focus on relevant features
use_cols = ["date_received", "city","state", "zip_code", "comment_id", "comment_text", 
            "sentiment_score", "nn_stance", "nn_stance_score", "stance_source"
]



dtypes = {
    "date_received": str, "city": str, "state": str, "zip_code": str,
    "comment_id": str, "comment_text": str, "nn_stance": str, "stance_source": str
}

with zipfile.ZipFile(ZIP_PATH) as zf:
    csv_members = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
    with z.open(csv_members[0]) as f:
        df = pd.read_csv(f, usecols=use_cols, dtype=dtypes)


# Makes sure stray/corrupted entries become NaN via coercing 
df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
df["nn_stance_score"] = pd.to_numeric(df["nn_stance_score"], errors="coerce")


# normalize string columns to help with merging
df["state"] = df["state"].str.strip().str.upper() # Los Angeles --> los angeles 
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

# Time Chart: Daily counts of favor/oppose/unclear comments over 2017 (majority of comments)

df["day"] = pd.to_datetime(df["date_received"], errors="coerce").dt.date
daily_df = (
    df.dropna(subset=["day", "nn_stance"]).groupby(["day", "nn_stance"])
    .size()
    .unstack(fill_value=0)
)

# daily_df.to_csv(OUT_DIR / "daily_stance_timeline.csv")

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

# zip_df.to_csv(OUT_DIR / "sentiment_by_zip.csv", index=False)











