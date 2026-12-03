import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("API_KEY")
api_root = os.getenv("API_ROOT")
data_path = Path(__file__).resolve().parent / "data"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)


def get(endpoint, params=None):
	time.sleep(4)

	response = requests.get(
		f"{api_root}{endpoint}",
		headers={"X-Api-Key": api_key},
		params=params
	)
	response.raise_for_status()

	return response.json()


def get_all(endpoint, filters):
	records = {}
	while True:
		for page in range(1, 21):
			params = {
				**filters,
				"page[size]": 250,
				"page[number]": page,
				"sort": "lastModifiedDate,documentId",
			}
			result = get(endpoint, params)
			batch = result["data"]

			for record in batch:
				records[record["id"]] = record

			if page * 250 >= result["meta"]["totalElements"]:
				return list(records.values())

		# After page 20, start the next query
		stamp = pd.Timestamp(batch[-1]["attributes"]["lastModifiedDate"])
		boundary = stamp.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M:%S")
		filters = {**filters, "filter[lastModifiedDate][ge]": boundary}


def comments_for_docket(docket_id, allow_duplicates=False):
	csv_path = data_path / f"{docket_id}.csv"

	if csv_path.is_file():
		return pd.read_csv(
			csv_path,
			dtype=str,
			keep_default_na=False
		)

	comments = {}
	documents = get_all("documents", {"filter[docketId]": docket_id})

	for document in documents:

		object_id = document["attributes"]["objectId"]
		summaries = get_all("comments", {"filter[commentOnId]": object_id})

		for summary in summaries:
			comment_id = summary["id"]

			if not allow_duplicates and comment_id in comments:
				continue

			detail = get(f"comments/{comment_id}", {"include": "attachments"})

			row = detail["data"].copy()
			row["attachments"] = detail.get("included", [])
			row["source_document"] = document
			row["search_result"] = summary

			row["response_metadata"] = {
				key: value for key, value in detail.items() if key not in ("data", "included")
			}
			comments[comment_id] = row

	if comments:
		df = pd.json_normalize(list(comments.values()))

	else:
		df = pd.DataFrame(columns=["id"])

	df.to_csv(csv_path, index=False)
	return df
