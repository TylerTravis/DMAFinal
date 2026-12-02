from pathlib import Path
from cycler import cycler
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

plt.rcParams["axes.prop_cycle"] = cycler(color=["#08589e", "#4eb3d3", "#7bccc4"])

ZIP_PATH =  Path("data/fcc_cleaned.csv.zip")
OUT_DIR = Path("fcc_outputs")
OUT_DIR.mkdir(exist_ok=True)


# removed some columns to reduce memory usage and focus on relevant features
use_cols = ["date_received", "city","state", "zip_code", "comment_text", 
            "sentiment_score", "nn_stance", "nn_stance_score", "stance_source"
]

dtypes = {
    "date_received": str, "city": str, "state": str, "zip_code": str,
    "comment_text": str, "nn_stance": str, "stance_source": str
}

weekly_parts = []
zip_parts = []
reviewed_parts = []
total_rows = 0

# load the data in chunks to reduce memory usage, since the full dataset is ~1.3M rows and can exceed RAM limits
    # FAR exceeded my RAM limit when I tried to load the full dataset at once, 
    # so this is a workaround to process it in smaller chunks :/


print("Streaming data in 500k-row chunks (low RAM mode)...", flush=True)
with zipfile.ZipFile(ZIP_PATH) as zf:
    csv_members = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
    with zf.open(csv_members[0]) as f:
        for i, chunk in enumerate(pd.read_csv(f, usecols=use_cols, dtype=dtypes, chunksize=500_000), start=1):
            total_rows += len(chunk)

            chunk["sentiment_score"] = pd.to_numeric(chunk["sentiment_score"], errors="coerce")
            chunk["nn_stance_score"] = pd.to_numeric(chunk["nn_stance_score"], errors="coerce")
            chunk["state"] = chunk["state"].str.strip().str.upper()
            chunk["nn_stance"] = chunk["nn_stance"].str.strip().str.lower()
            chunk["stance_source"] = chunk["stance_source"].str.strip().str.lower()

            rev = chunk[chunk["stance_source"] == "reviewed"].dropna(
                subset=["comment_text", "nn_stance", "sentiment_score"]
            )[["comment_text", "nn_stance", "sentiment_score"]]
            if not rev.empty:
                reviewed_parts.append(rev)

            chunk = chunk.drop(columns=["comment_text"])

            day = pd.to_datetime(chunk["date_received"], errors="coerce")
            valid_t = chunk.assign(day=day).dropna(subset=["day", "nn_stance"])
            valid_t = valid_t[(valid_t["day"] >= "2017-04-01") & (valid_t["day"] <= "2017-12-31")]
            if not valid_t.empty:
                w = (
                    valid_t.groupby([pd.Grouper(key="day", freq="W"), "nn_stance"])
                    .size()
                    .unstack(fill_value=0)
                )
                weekly_parts.append(w)

            z5 = chunk["zip_code"].str.replace(r"\D", "", regex=True).str[:5].str.zfill(5)
            valid_z = chunk.assign(z5=z5)[(z5.str.len() == 5) & chunk["nn_stance_score"].notna()]
            if not valid_z.empty:
                zp = valid_z.groupby("z5", as_index=False).agg(
                    city=("city", "first"),
                    state=("state", "first"),
                    total_comments=("nn_stance_score", "count"),
                    sum_nn=("nn_stance_score", "sum"),
                    sum_vader=("sentiment_score", "sum"),
                    vader_count=("sentiment_score", "count"),
                )
                zip_parts.append(zp)

            if i % 5 == 0:
                print(f"  Processed {total_rows:,} rows...", flush=True)

# Makes sure stray/corrupted entries become NaN via coercing 
# df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
# df["nn_stance_score"] = pd.to_numeric(df["nn_stance_score"], errors="coerce")


# # normalize string columns to help with merging
# df["state"] = df["state"].str.strip().str.upper() # Los Angeles --> los angeles 
# df["nn_stance"] = df["nn_stance"].str.strip().str.lower()
# df["stance_source"] = df["stance_source"].str.strip().str.lower()


# Time Chart: Weekly counts of favor/oppose/unclear comments over 2017 (majority of comments)

# df["day"] = pd.to_datetime(df["date_received"], errors="coerce")

# using weeks instead of days to reduce noise and make trends more visible
weekly_df = (
    pd.concat(weekly_parts).groupby(level=0).sum().sort_index()
)

for col in ["favor", "oppose", "unclear"]:
    if col not in weekly_df.columns:
        weekly_df[col] = 0


# Time Chart Display
fig, ax = plt.subplots(figsize=(11.5, 5.2))
ax.plot(weekly_df.index, weekly_df["favor"], label="Favor Net Neutrality (Keep Title II)", color="#08589e", lw=2.4)
ax.plot(weekly_df.index, weekly_df["oppose"], label="Oppose Net Neutrality (Repeal Title II)", color="#4eb3d3", lw=2.4)
ax.plot(weekly_df.index, weekly_df["unclear"], label="Unclear / Neutral", color="#7bccc4", lw=1.6, ls="--")

ax.set_title("FCC Net Neutrality Comment Stance Over Time (Weekly, 2017 Docket 17-108)")
ax.set_ylabel("Weekly Comment Filings")
ax.legend(loc="upper right", frameon=True)
fig.tight_layout()
fig.savefig(OUT_DIR / "stance_over_time.png", dpi=300)
plt.close(fig)
# might add some highlighted events to the chart later, like important milestones.



# Sentiment by Zip Code


zip_df = (
pd.concat(zip_parts)
    .groupby("z5", as_index=False)
    .agg(
        city=("city", "first"),
        state=("state", "first"),
        total_comments=("total_comments", "sum"),
        sum_nn=("sum_nn", "sum"),
        sum_vader=("sum_vader", "sum"),
        vader_count=("vader_count", "sum"),
    )
)

zip_df["mean_nn_score"] = zip_df["sum_nn"] / zip_df["total_comments"]
zip_df["mean_vader_score"] = zip_df["sum_vader"] / zip_df["vader_count"].replace(0, np.nan)
zip_df = zip_df.sort_values("total_comments", ascending=False)

# df["z5"] = df["zip_code"].str.replace(r"\D", "", regex=True).str[:5].str.zfill(5)
# valid_z = df[(df["z5"].str.len() == 5) & df["nn_stance_score"].notna()]

active_zips = zip_df[zip_df["total_comments"] >= 50].copy()
top15 = active_zips.head(15).iloc[::-1]


# grouped horizontal bar chart comparing the supervised nn_stance vs VADER
fig, ax = plt.subplots(figsize=(9, 6))
y_pos = np.arange(len(top15))

ax.barh(y_pos + 0.18, top15["mean_nn_score"], height=0.35, label="Supervised NN Stance [-1, +1]")
ax.barh(y_pos - 0.18, top15["mean_vader_score"], height=0.35, label="Baseline VADER Score [-1, +1]")

ax.set_yticks(y_pos)
ax.set_yticklabels(
    [f"{z} ({str(c).title()}, {s} | n={n:,})" for z, c, s, n in zip(top15["z5"], top15["city"], top15["state"], top15["total_comments"])],
    fontsize=9
)

ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-1.05, 1.05)
ax.set_xlabel("Mean Score (-1 = Oppose NN, +1 = Favor NN)")
ax.set_title("Top 15 Most Active ZIP Codes: Supervised Stance vs. VADER")
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(OUT_DIR / "top15_zips_stance_vs_vader.png", dpi=300)
plt.close(fig)


# Histogram illustrating how mean stance is distributed across all active US ZIPs
fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.hist(active_zips["mean_nn_score"], bins=40, alpha=0.88, edgecolor="white")

med_score = active_zips["mean_nn_score"].median()
ax.axvline(med_score, color="#084f91", ls="--", lw=2.0, label=f"Median ZIP Score: {med_score:.2f}")
ax.axvline(0, color="black", lw=0.8)

ax.set_xlabel("Mean Net Neutrality Stance Score per ZIP [-1, +1]")
ax.set_ylabel("Number of U.S. ZIP Codes (n >= 50 filings)")
ax.set_title(f"Stance Distribution Across {len(active_zips):,} Active ZIP Codes")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "national_zip_distribution.png", dpi=300)
plt.close(fig)



# Confusion Matrix Display

# auditing vader: checking how well Vader does in comparison with our reviewed labels
reviewed_df = pd.concat(reviewed_parts, ignore_index=True)

reviewed_unique = reviewed_df.groupby("comment_text", as_index=False).agg(
    nn_stance=("nn_stance", "first"),
    sentiment_score=("sentiment_score", "first"),
    filings=("nn_stance", "count")
)

s = reviewed_unique["sentiment_score"]
reviewed_unique["vader_pred"] = np.where(s >= 0.05, "favor", np.where(s <= -0.05, "oppose", "unclear"))

labels = ["favor", "oppose", "unclear"]
display_labels = ["Favor", "Oppose", "Unclear"]

print("\n--- BASELINE VADER VS. REVIEWED COMMENTS (UNIQUE TEMPLATES) ---")
print(classification_report(reviewed_unique["nn_stance"], reviewed_unique["vader_pred"], labels=labels, zero_division=0))

fig, ax = plt.subplots(figsize=(6, 5))
cm_unique = confusion_matrix(reviewed_unique["nn_stance"], reviewed_unique["vader_pred"], labels=labels)
ConfusionMatrixDisplay(cm_unique, display_labels=display_labels).plot(ax=ax, cmap="GnBu", colorbar=False)

acc_u = accuracy_score(reviewed_unique["nn_stance"], reviewed_unique["vader_pred"])
f1_u = f1_score(reviewed_unique["nn_stance"], reviewed_unique["vader_pred"], average="macro", zero_division=0)
ax.set_title(f"Baseline VADER vs. Reviewed Comments (n={len(reviewed_unique)})\nAccuracy: {acc_u:.1%} | Macro F1: {f1_u:.2f}")
ax.set_xlabel("Baseline VADER Prediction")
ax.set_ylabel("Human-Reviewed True Stance")
fig.tight_layout()
fig.savefig(OUT_DIR / "vader_cm_unique.png", dpi=300)
plt.close(fig)




