import re
import pandas as pd

def county_key(state, county):
	name = county.strip().upper().translate(str.maketrans("ÁÉÍÓÚÜÑ", "AEIOUUN"))
	name = re.sub(r"\s+(COUNTY|PARISH)$", "", name)
	name = re.sub(r"\bSAINT(E?)\b", r"ST\1", name)

	return state.strip().upper(), re.sub(r"[^A-Z0-9]", "", name)

def county_winners(csv_path="data/countypres_2000-2024.csv"):
	votes = pd.read_csv(csv_path, dtype={"county_fips": "string"})

	# KC Exception
	kansas_city = (votes["state_po"] == "MO") & (votes["county_name"] == "KANSAS CITY")

	votes = votes[(votes["year"] == 2024) & (votes["state_po"] != "AK") & ~kansas_city]
	votes = votes.dropna(subset=["party"])

	is_total = votes["mode"] == "TOTAL"
	has_total = is_total.groupby([votes["county_fips"], votes["party"]]).transform("any")

	votes = votes[is_total | ~has_total]

	groups = ["state_po", "county_name", "county_fips", "party"]
	totals = votes.groupby(groups)["candidatevotes"].sum(min_count=1)

	highest = totals.groupby(level="county_fips").transform("max")
	winners = totals[totals == highest]

	result = {}

	for state, county, _, party in winners.index:
		key = county_key(state, county)

		if key in result:
			raise ValueError(f"Multiple winners or counties share the key {key}")

		result[key] = party

	return result