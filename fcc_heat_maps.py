from collections import Counter
from pathlib import Path
import unicodedata
import geopandas as gpd
from dotenv import load_dotenv
import os
from matplotlib.colors import LogNorm, Normalize
import pandas as pd
import matplotlib.pyplot as plt

# Env Vars
load_dotenv()
TOP_N = int(os.getenv("TOP_N"))

def city_name(city):
	words = unicodedata.normalize('NFKC', city).casefold().split()

	if len(words) > 1:
		if words[0] in ['st', 'st.']:
			words[0] = 'saint'

		if words[0] in ['ft', 'ft.']:
			words[0] = 'fort'

	return ' '.join(words)


def clean_zip(code):
	code = code.strip()

	if len(code) == 10 and code[5] == '-':
		code = code[:5] + code[6:]

	if len(code) in [5, 9] and code.isascii() and code.isdigit():
		return code[:5]

	return ''


def state_code(value, state_codes):
	state = str(value).strip().upper()
	return state_codes.get(state, state)


def count_locations(source, state_codes):
	columns = ['state', 'city', 'zip_code']

	if isinstance(source, pd.DataFrame):
		chunks = [source]

	else:
		chunks = pd.read_csv(
			source,
			usecols=columns,
			dtype='string',
			chunksize=250_000,
			keep_default_na=False
		)

	# Counters
	state_counts = Counter()
	city_counts = Counter()
	zip_counts = Counter()
	total = 0

	for chunk in chunks:
		total += len(chunk)

		for state, count in chunk['state'].value_counts().items():
			state_counts[state_code(state, state_codes)] += count

		# Distinguish cities with same name
		for (state, city), count in chunk.value_counts(['state', 'city']).items():
			city_counts[(state_code(state, state_codes), city_name(str(city)))] += count

		for code, count in chunk['zip_code'].value_counts().items():
			zip_counts[clean_zip(str(code))] += count

	return total, state_counts, city_counts, zip_counts


def make_location_maps(source='data/fcc_comments.csv', output_dir='fcc_maps'):
	geography = Path(__file__).with_name('fcc_map_shapes.gpkg')

	states = gpd.read_file(geography, layer='states')
	cities = gpd.read_file(geography, layer='cities')

	zips = gpd.read_file(geography, layer='zips')
	grid = gpd.read_file(geography, layer='grid')

	state_codes = dict(zip(states['label'].str.upper(), states['state']))
	total, state_counts, city_counts, zip_counts = count_locations(source, state_codes)

	states['filings'] = states['state'].map(state_counts)
	cities['filings'] = [city_counts[key] for key in zip(cities['state'], cities['city'])]
	zips['filings'] = zips['zip_code'].map(zip_counts)

	city_squares = grid.merge(
		cities.groupby('cell')['filings'].sum(),
		on='cell'
	)

	zip_squares = grid.merge(
		zips.groupby('cell')['filings'].sum(),
		on='cell'
	)

	highest = max(
		2,
		city_squares['filings'].max(),
		zip_squares['filings'].max()
	)

	heat_scale = LogNorm(
		vmin=1,
		vmax=highest
	)

	folder = Path(output_dir)
	folder.mkdir(parents=True, exist_ok=True)

	paths = {}

	maps = [('state', states, states), ('city', cities, city_squares), ('zip', zips, zip_squares)]

	for name, places, shapes in maps:
			ax = states.plot(color='lightgray', figsize=(12, 7.6))
			fig = ax.get_figure()

			fig.subplots_adjust(
				right=0.75,
				left=0.05,
				top=0.9,
				bottom=0.05
			)

			filled = shapes[shapes['filings'] > 0]

			scale = Normalize(
				vmin=0,
				vmax=max(
					1,
					states['filings'].max()
				)
			)

			units = 'Filings per state'

			if name != 'state':
				scale = heat_scale
				units = 'Filings per 25 km square (log scale)'

			if not filled.empty:
				filled.plot(
					ax=ax,
					column='filings',
					cmap='GnBu',
					norm=scale,
					legend=True,
					legend_kwds={
						'label': units,
						'orientation':
							'horizontal',
						'shrink': 0.65,
						'pad': 0.05
					}
				)

			states.boundary.plot(ax=ax, color='gray', linewidth=.4)
			ax.text(200, 50, 'Alaska', ha='center')
			ax.text(350, 50, 'Hawaii', ha='center')
			ax.set_axis_off()

			title = 'ZIP code' if name == 'zip' else name
			fig.suptitle('FCC net neutrality filings by ' + title, fontsize=24)

			mapped = places['filings'].sum()
			top = places[places['filings'] > 0].nlargest(TOP_N, 'filings')

			summary = f'Mapped filings\n{mapped:,} - {mapped / total:.1%}\n\nTop Ten locations\n'

			for place in top.itertuples():
				summary += f'\n{place.label} - {place.filings:,}'

			fig.text(
				0.75,
				0.75,
				summary,
				va='top',
				fontsize=12
			)

			paths[name] = folder / f'fcc_{name}_heatmap.png'

			fig.savefig(paths[name])
			plt.close(fig)

	return paths