import os
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from matplotlib.colors import LogNorm, Normalize

load_dotenv()
TOP_N = int(os.getenv("TOP_N"))

def city_name(city):
	# ASCII
	if not city.isascii():
		city = pd.Series([city], dtype=object).str.normalize("NFKC").iat[0]

	words = city.casefold().split()

	if len(words) > 1:
		prefixes = {"st": "saint", "st.": "saint", "ft": "fort", "ft.": "fort"}
		words[0] = prefixes.get(words[0], words[0])

	return " ".join(words)


def clean_zip(code):
	code = code.strip()

	if len(code) == 10 and code[5] == "-":
		code = code[:5] + code[6:]

	if len(code) in (5, 9) and code.isascii() and code.isdigit():
		return code[:5]

	return ""


def state_code(value, state_codes):
	state = str(value).strip().upper()
	return state_codes.get(state, state)


def count_locations(source, state_codes):
	if isinstance(source, pd.DataFrame):
		chunks = [source]
	else:
		chunks = pd.read_csv(
			source,
			usecols=[
				"state",
				"city",
				"zip_code"
			],
			dtype="string",
			chunksize=250_000,
			keep_default_na=False,
		)

	state_counts = {}
	city_counts = {}
	zip_counts = {}
	total = 0

	for chunk in chunks:
		total += len(chunk)

		for state, count in chunk["state"].value_counts().items():
			state = state_code(state, state_codes)
			state_counts[state] = state_counts.get(state, 0) + count

		for (state, city), count in chunk.value_counts(["state", "city"]).items():
			key = state_code(state, state_codes), city_name(str(city))
			city_counts[key] = city_counts.get(key, 0) + count

		for code, count in chunk["zip_code"].value_counts().items():
			zip = clean_zip(str(code))
			zip_counts[zip] = zip_counts.get(zip, 0) + count

	return total, state_counts, city_counts, zip_counts


def make_location_maps(source="data/fcc_comments.csv", output_dir="fcc_maps"):
	geography = Path(__file__).with_name("fcc_map_shapes.gpkg")
	states = gpd.read_file(geography, layer="states")
	cities = gpd.read_file(geography, layer="cities")
	zips = gpd.read_file(geography, layer="zips")
	grid = gpd.read_file(geography, layer="grid")

	state_codes = dict(zip(states["label"].str.upper(), states["state"]))
	total, state_counts, city_counts, zip_counts = count_locations(source, state_codes)
	states["filings"] = states["state"].map(lambda state: state_counts.get(state, 0))
	cities["filings"] = [city_counts.get(key, 0) for key in zip(cities["state"], cities["city"])]
	zips["filings"] = zips["zip_code"].map(lambda code: zip_counts.get(code, 0))

	def grid_counts(places):
		return grid.merge(places.groupby("cell")["filings"].sum(), on="cell")

	city_grid = grid_counts(cities)
	zip_grid = grid_counts(zips)

	state_scale = Normalize(
		vmin=0,
		vmax=max(
			1,
			states["filings"].max()
		)
	)

	grid_scale = LogNorm(
		vmin=1,
		vmax=max(
			2,
			city_grid["filings"].max(),
			zip_grid["filings"].max())
	)

	grid_units = "Filings per 25 km square (log scale)"

	maps = [
		("state", states, states, state_scale, "Filings per state"),
		("city", cities, city_grid, grid_scale, grid_units),
		("zip", zips, zip_grid, grid_scale, grid_units),
	]

	folder = Path(output_dir)
	folder.mkdir(parents=True, exist_ok=True)
	paths = {}

	for name, places, shapes, scale, units in maps:
		ax = states.plot(color="lightgray", figsize=(12, 7.6))
		fig = ax.get_figure()

		fig.subplots_adjust(
			right=0.75,
			left=0.05,
			top=0.9,
			bottom=0.05
		)

		filled = shapes[shapes["filings"] > 0]

		if not filled.empty:
			filled.plot(
				ax=ax,
				column="filings",
				cmap="GnBu",
				norm=scale,
				legend=True,
				legend_kwds={
					"label": units,
					"orientation": "horizontal",
					"shrink": 0.65,
					"pad": 0.05
				},
			)

		states.boundary.plot(
			ax=ax,
			color="gray",
			linewidth=0.4
		)

		ax.text(
			200,
			50,
			"Alaska",
			ha="center"
		)

		ax.text(
			350,
			50,
			"Hawaii",
			ha="center"
		)

		ax.set_axis_off()

		title = "ZIP code" if name == "zip" else name

		fig.suptitle(
			f"FCC net neutrality filings by {title}",
			fontsize=24
		)

		mapped = places["filings"].sum()
		top = places[places["filings"] > 0].nlargest(TOP_N, "filings")
		summary = f"Mapped filings\n{mapped:,} - {mapped / total:.1%}\n\nTop Ten locations\n"

		for place in top.itertuples():
			summary += f"\n{place.label} - {place.filings:,}"

		fig.text(0.75, 0.75, summary, va="top", fontsize=12)

		paths[name] = folder / f"fcc_{name}_heatmap.png"
		fig.savefig(paths[name])

		plt.close(fig)

	return paths
