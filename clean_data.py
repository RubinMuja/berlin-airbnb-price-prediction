import pandas as pd

df = pd.read_csv("data/listings.csv")

columns = [
    "price",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "room_type",
    "neighbourhood_cleansed"
]

df = df[columns]

df = df.dropna()

df["price"] = (
    df["price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df = df[(df["price"] > 10) & (df["price"] < 1000)]

df.to_csv("data/clean_listings.csv", index=False)

print("Cleaned dataset saved.")
print("Rows remaining:", len(df))
print(df.head())
