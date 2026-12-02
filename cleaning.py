import pandas as pd

fcc_uncleaned = pd.read_csv("data/fcc_with_stance.csv")
fcc_cleaned = fcc_uncleaned.dropna()
fcc_cleaned.to_csv("data/fcc_cleaned.csv", index=False)

print(fcc_cleaned.shape)