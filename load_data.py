import pandas as pd

df = pd.read_csv("data/listings.csv")

print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())
