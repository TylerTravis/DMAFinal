import pandas as pd
from sklearn.linear_model import LogisticRegression
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ANALYSIS = False

features_csv = "data/fcc_combined_features.csv"

if ANALYSIS:
	comments = pd.read_csv(
		features_csv,
		usecols=["comment_text"]
	)["comment_text"]
	counts = comments.value_counts().head(100)

	top_comments = counts.rename_axis("comment_text").reset_index(name="filings")
	top_comments["nn_stance"] = ""
	top_comments.to_csv(
		"data/nn_stance_review.csv",
		index=False
	)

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
	words = text.lower().replace("’", "'").split()
	text = " ".join(words)

	matches = [phrase in text for phrase in phrases]

	return matches + [float(tone)]


labels = pd.read_csv(
	"data/nn_stance_labeled.csv",
	keep_default_na=False
)

reviewed = labels.set_index("comment_text")["nn_stance"]
training = labels[labels["nn_stance"].isin(["favor", "oppose"])]

analyzer = SentimentIntensityAnalyzer()

training_features = []

for text in training["comment_text"]:
	tone = analyzer.polarity_scores(text)["compound"]
	training_features.append(features(text, tone))

model = LogisticRegression().fit(training_features, training["nn_stance"] == "favor")

stance_scores = {"favor": 1.0, "oppose": -1.0, "unclear": 0.0}

chunks = pd.read_csv(
	features_csv,
	dtype=str,
	keep_default_na=False,
	chunksize=50_000
)

for i, chunk in enumerate(chunks):
	text = chunk["comment_text"]
	stance = text.map(reviewed)
	predict = stance.isna() & (text.str.strip() != "")

	chunk["nn_stance"] = stance.fillna("unclear")
	chunk["nn_stance_score"] = stance.map(stance_scores)
	chunk["stance_source"] = "blank"
	chunk.loc[stance.notna(), "stance_source"] = "reviewed"

	if predict.any():
		# Repeated comments use the first tone seen
		distinct = chunk.loc[predict, ["comment_text", "sentiment_score"]]
		distinct = distinct.drop_duplicates("comment_text")
		inputs = [features(row.comment_text, row.sentiment_score) for row in distinct.itertuples()]

		probabilities = pd.Series(model.predict_proba(inputs)[:, 1], index=distinct["comment_text"])
		p = text[predict].map(probabilities)

		chunk.loc[predict, "nn_stance"] = ["favor" if value > 0.5 else "oppose" for value in p]
		chunk.loc[predict, "nn_stance_score"] = 2 * p - 1
		chunk.loc[predict, "stance_source"] = "predicted"

	chunk.to_csv(
		"data/fcc_with_stance.csv",
		index=False,
		mode="w" if i == 0 else "a",
		header=(i == 0)
	)
