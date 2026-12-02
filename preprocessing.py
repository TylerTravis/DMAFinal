from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import zipcodes
from counties_and_votes import county_key, county_winners
import pandas as pd
from dotenv import load_dotenv
import os
from zip_income import income_by_zip

load_dotenv()
TOP_N = os.getenv("TOP_N")

skip_cols = [
	"submission_type",
	"submission_id",
	"express_comment",
	"contact_email",
	"address_line_1",
	"address_line_2"
]

fcc_df_purged = pd.read_csv(
	"data/fcc_comments.csv",
	usecols=lambda col: col not in skip_cols,
	dtype={"zip_code": "string"},
).dropna(subset=["zip_code"])

# Baseline Sentiment Analysis without labeled data
analyzer = SentimentIntensityAnalyzer()
comments = fcc_df_purged["comment_text"]

sentiment_scores = {
	text: analyzer.polarity_scores(text)["compound"]
	for text in comments.dropna().unique()
	if text.strip()
}

fcc_df_purged["sentiment_score"] = comments.map(sentiment_scores).astype("float32")

# Format ZIP codes before looking up counties
zip_codes_formatted = fcc_df_purged["zip_code"].str.strip().str.extract(
	r"^([0-9]{5})(?:-?[0-9]{4})?$",
	expand=False
)
zip_data = pd.DataFrame({"zip_code": zip_codes_formatted.dropna().unique()})

# Counties and Party Winners for ZIP Codes
winners = county_winners()
county_by_zip = {}
party_by_zip = {}
county_key_by_zip = {}

for code in zip_data["zip_code"]:
	matches = zipcodes.matching(str(code))
	if not matches:
		continue

	record = matches[0]
	county = record.get("county")
	state = record.get("state")

	if county:
		county_by_zip[code] = county
		if state:
			key = county_key(state, county)
			county_key_by_zip[code] = key
			party_by_zip[code] = winners.get(key)

fcc_df_purged["county"] = zip_codes_formatted.map(county_by_zip).astype("category")
fcc_df_purged["winning_party"] = zip_codes_formatted.map(party_by_zip).astype("category")

# Median ZIP code household income
zip_incomes = income_by_zip()
fcc_df_purged["median_household_income"] = zip_codes_formatted.map(zip_incomes)

# Median of ZIP incomes within each county
zip_data["county_key"] = zip_data["zip_code"].map(county_key_by_zip)
zip_data["median_household_income"] = zip_data["zip_code"].map(zip_incomes)
zip_data["county_median_zip_income"] = (
	zip_data.groupby("county_key")["median_household_income"].transform("median")
)

county_income_by_zip = zip_data.set_index("zip_code")["county_median_zip_income"]
fcc_df_purged["county_median_zip_income"] = zip_codes_formatted.map(county_income_by_zip)

# Export as CSV
fcc_df_purged.to_csv('data/fcc_combined.csv', index=False)
fcc_df_purged.head()