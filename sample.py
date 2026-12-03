import pandas as pd

full_df = pd.read_csv("data/fcc_cleaned.csv")

sample_df = full_df.head(100)

sample_df.to_csv('data/fcc_sample.csv', index=False)