import os
from dotenv import load_dotenv
from pathlib import Path
import pandas as pd
import requests

load_dotenv()
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")

def income_by_zip(cache_path="data/zip_income_2017.csv"):
	path = Path(cache_path)

	if path.exists():
		income = pd.read_csv(path, dtype={"zip_code": "string"})
	else:
		response = requests.get(
			"https://api.census.gov/data/2017/acs/acs5",
			params={
				"get": "B19013_001E",
				"for": "zip code tabulation area:*",
				"key": CENSUS_API_KEY,
			}
		)
		response.raise_for_status()
		rows = response.json()

		income = pd.DataFrame(rows[1:], columns=rows[0]).rename(columns={
			"zip code tabulation area": "zip_code",
			"B19013_001E": "median_household_income",
		})
		income = income[["zip_code", "median_household_income"]].drop_duplicates()
		path.parent.mkdir(parents=True, exist_ok=True)
		income.to_csv(path, index=False)

	amounts = income.set_index("zip_code", verify_integrity=True)["median_household_income"]
	amounts = pd.to_numeric(amounts).astype("Int64")

	return amounts.where(amounts >= 0)



