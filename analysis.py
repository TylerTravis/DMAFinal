from acquisition import comments_for_docket
from dotenv import load_dotenv
import os
import pandas as pd
import matplotlib.pyplot as plt
from fcc_heat_maps import make_location_maps


# Env Vars
load_dotenv()
TOP_N = os.getenv("TOP_N")

# Input NN or BBB for different workflows
WORKFLOW = 'NN'

if WORKFLOW == 'BBB':
	# ADD DOCKETS HERE
	docket_IDs = [
		# Revision to Regulations Regarding Oil and Gas Leasing; Stipulations and Information Notices
		"BLM-2025-0140",
		# Guidance on Eligible Investments for Trump Accounts
		"IRS-2026-1090"
	]

	docket_dfs = {docket_ID: comments_for_docket(docket_ID) for docket_ID in docket_IDs}

	def merge_dockets(docket_dfs):
		if isinstance(docket_dfs, dict):
			dfs = []
			for i, (docket_id, df) in enumerate(docket_dfs.items()):
				df.assign(docket_id=docket_id, docket_index=i)
				dfs.append(df)

		elif isinstance(docket_dfs, list):
			dfs = []
			for i, df in enumerate(docket_dfs):
				df.assign(docket_id=i, docket_index=i)
				dfs.append(df)

		else:
			raise TypeError("Expected a list or dictionary of DataFrames.")

		if not dfs:
			raise ValueError("No DataFrames or empty DataFrames were provided.")

		return pd.concat(dfs, ignore_index=True)

	merged_df = merge_dockets(docket_dfs)
elif WORKFLOW == 'NN':
	# Net Neutrality FCC Comments (24MM)
	# https://huggingface.co/datasets/slnader/fcc-comments/resolve/main/fcc.tar.gz

	# EDA Goal: Understand Context of Comments made
	TOP_N = 10

	# Columns to analyze
	analysis_cols = {
		'date_received': 'line',
		'contact_email': 'bar',
		'city': 'bar',
		'state': 'bar',
		'zip_code': 'bar',
		'comment_text': 'bar'
	}

	fcc_df = pd.read_csv(
		"data/fcc_comments.csv",
		usecols=list(analysis_cols),
		dtype={"zip_code": "string"}
	)

	for col, kind in analysis_cols.items():
		counts = fcc_df[col].value_counts(sort=False)
		fig, ax = plt.subplots(figsize=(10, 5))

		if kind == "line":
			counts.index = pd.to_datetime(counts.index)
			daily = counts.resample("D").sum()
			daily.plot.line(ax=ax)

			ax.set(
				title="FCC Filings Per Day",
				xlabel="Date received",
				ylabel="Filings"
			)

		else:
			top = counts.nlargest(TOP_N).sort_values()

			if col == "comment_text":
				top.index = top.index.str.replace(r"\s+", " ", regex=True).str[:65]

			top.plot.barh(ax=ax)
			ax.set(
				title=f"Top {len(top)} values for {col.replace('_', ' ')}",
				xlabel="Filings",
				ylabel="",
			)

		fig.tight_layout()

	# plt.show()

	# Filter unnnecessary information

	# Heat Maps
	make_location_maps(fcc_df)
