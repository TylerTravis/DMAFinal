import pandas as pd
import zipcodes
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from counties_and_votes import county_key, county_winners
from zip_income import income_by_zip

skip_cols = [
	"submission_type",
	"submission_id",
	"express_comment",
	"contact_email",
	"address_line_1",
	"address_line_2",
]
fcc_df_purged = pd.read_csv(
	"data/fcc_comments.csv",
	usecols=lambda column: column not in skip_cols,
	dtype={"zip_code": "string"},
).dropna(subset=["zip_code"])

comments = fcc_df_purged["comment_text"]
analyzer = SentimentIntensityAnalyzer()
scores = {}

for text in comments.dropna().unique():
	if text.strip():
		scores[text] = analyzer.polarity_scores(text)["compound"]

fcc_df_purged["sentiment_score"] = comments.map(scores).astype("float32")

zip_codes = fcc_df_purged["zip_code"].str.strip().str.extract(
  r"^([0-9]{5})(?:-?[0-9]{4})?$",
	expand=False
)

winners = county_winners()
rows = []

for code in zip_codes.dropna().unique():
	matches = zipcodes.matching(str(code))
	place = matches[0] if matches else {}
	county = place.get("county") or None
	state = place.get("state")

	key = county_key(state, county) if county and state else None
	rows.append((code, county, winners.get(key), key))

# Ensure each ZIP counts once toward median
by_zip = pd.DataFrame(rows, columns=["zip_code", "county", "winning_party", "county_key"])
by_zip = by_zip.set_index("zip_code")
by_zip["median_household_income"] = income_by_zip().reindex(by_zip.index)

county_incomes = by_zip.groupby("county_key")["median_household_income"]
by_zip["county_median_zip_income"] = county_incomes.transform("median")

for column in ["county", "winning_party"]:
	fcc_df_purged[column] = zip_codes.map(by_zip[column]).astype("category")
for column in ["median_household_income", "county_median_zip_income"]:
	fcc_df_purged[column] = zip_codes.map(by_zip[column])

fcc_df_purged.to_csv(
	"data/fcc_combined.csv",
	index=False
)
