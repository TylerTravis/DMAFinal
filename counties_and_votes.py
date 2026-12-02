import re
import unicodedata

import pandas as pd

def county_key(state, county):
	name = unicodedata.normalize("NFKD", county.strip().upper())

	name = "".join(c for c in name if not unicodedata.combining(c))

	name = re.sub(r"\s+(COUNTY|PARISH)$", "", name)
	name = re.sub(r"\bSAINT\b", "ST", name)
	name = re.sub(r"\bSAINTE\b", "STE", name)

	return state.strip().upper(), re.sub(r"[^A-Z0-9]", "", name)


def county_winners(csv_path="data/countypres_2000-2024.csv"):
	votes = pd.read_csv(csv_path, dtype={"county_fips": "string"})

	kansas_city = votes["state_po"].eq("MO") & votes["county_name"].eq("KANSAS CITY")

	votes = votes.loc[
		votes["year"].eq(2024)
		& votes["state_po"].ne("AK")
		& ~kansas_city
		& votes["party"].notna()
	].copy()

	votes["is_total"] = votes["mode"].eq("TOTAL")
	has_total = votes.groupby(["county_fips", "party"])["is_total"].transform("any")
	votes = votes.loc[votes["is_total"] | ~has_total]

	parties = votes.groupby(
		["state_po", "county_name", "county_fips", "party"],
		as_index=False
	)["candidatevotes"].sum(min_count=1)
	highest = parties.groupby("county_fips")["candidatevotes"].transform("max")
	winners = parties.loc[parties["candidatevotes"].eq(highest)]

	result = {}

	for row in winners.itertuples():
		key = county_key(row.state_po, row.county_name)
		if key in result:
			raise ValueError(f"Multiple winners or counties share the key {key}")
		result[key] = row.party

	return result
