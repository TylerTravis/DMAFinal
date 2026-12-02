import pandas as pd
import zipcodes

# Read data
fcc_df = pd.read_csv(
	"data/fcc_combined.csv",
	dtype=str,
	keep_default_na=False
)

comments = fcc_df["comment_text"]

# Use the ZIP's state so counties with the same name stay separate
zip_code = fcc_df["zip_code"].str.strip().str.extract(
	r"^([0-9]{5})(?:-?[0-9]{4})?$",
	expand=False
)
state_by_zip = {}

for code in zip_code.dropna().unique():
	matches = zipcodes.matching(str(code))

	if matches:
		state_by_zip[code] = matches[0]["state"]

# Count distinct non-empty texts and all filings within county
state = zip_code.map(state_by_zip)
county = fcc_df["county"].replace("", pd.NA)
county_comments = comments.where(comments.str.strip() != "").groupby([state, county])

fcc_df["county_unique_comments"] = county_comments.transform("nunique").astype("Int64")
fcc_df["county_unique_comment_share"] = (
	fcc_df["county_unique_comments"] / county_comments.transform("size")
)

# Char len
fcc_df["comment_length"] = comments.str.len()

print(fcc_df.shape)

# Export as CSV
fcc_df.to_csv("data/fcc_combined_features.csv", index=False)
