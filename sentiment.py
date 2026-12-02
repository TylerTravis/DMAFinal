import pandas as pd
from sklearn.linear_model import LogisticRegression
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

fcc_features_df = pd.read_csv('data/fcc_combined_features.csv')

ANALYSIS = False

if ANALYSIS:
	# Generate CSV with top 100 most common comments
	counts = fcc_features_df["comment_text"].value_counts()
	top_comments = counts.head(100).rename_axis("comment_text").reset_index(name="filings")

	top_comments["nn_stance"] = ""
	top_comments.to_csv("data/nn_stance_review.csv", index=False)

# Take that CSV and use it to label the rest of the dataset

# Simple phrases for training
phrases = [
	"support net neutrality",
	"support strong net neutrality",
	"title 2 oversight",
	"title ii oversight",
	"keep title ii",
	"protect net neutrality",
	"don't kill net neutrality",
	"repeal net neutrality",
	"repealing net neutrality",
	"roll back title ii",
	"repeal the",
	"government overreach",
	"internet takeover",
	"heavy-handed"
]


def features(text, tone):
	text = " ".join(text.lower().replace("’", "'").split())
	return [phrase in text for phrase in phrases] + [float(tone)]


# Train on reviewed comments
labels = pd.read_csv("data/nn_stance_labeled.csv", keep_default_na=False)
reviewed = labels.set_index("comment_text")["nn_stance"]
training = labels[labels["nn_stance"].isin(["favor", "oppose"])]

analyzer = SentimentIntensityAnalyzer()

X = [features(text, analyzer.polarity_scores(text)["compound"]) for text in training["comment_text"]]
model = LogisticRegression().fit(X, training["nn_stance"] == "favor")

# Score
chunks = pd.read_csv("data/fcc_combined_features.csv", chunksize=50000,
                     dtype=str, keep_default_na=False)

for i, chunk in enumerate(chunks):
	texts = chunk.drop_duplicates("comment_text").set_index("comment_text")
	stance = texts.index.to_series().map(reviewed)
	score = stance.map({"favor": 1.0, "oppose": -1.0, "unclear": 0.0})
	source = pd.Series("reviewed", index=texts.index)

	new = stance.isna() & (texts.index.str.strip() != "")
	if new.any():
		X = [features(text, tone) for text, tone in texts.loc[new, "sentiment_score"].items()]
		probability = model.predict_proba(X)[:, 1]

		score.loc[new] = 2 * probability - 1
		stance.loc[new] = ["favor" if p > 0.5 else "oppose" for p in probability]
		source.loc[new] = "predicted"

	source.loc[stance.isna()] = "blank"

	chunk["nn_stance"] = chunk["comment_text"].map(stance.fillna("unclear"))
	chunk["nn_stance_score"] = chunk["comment_text"].map(score)
	chunk["stance_source"] = chunk["comment_text"].map(source)

	chunk.to_csv(
		"data/fcc_with_stance.csv",
		index=False,
		mode="w" if i == 0 else "a",
		header=(i == 0)
	)

