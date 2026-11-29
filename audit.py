import pandas as pd
from pathlib import Path

raw = Path("data/raw")

for filename in ["subscribers.csv", "recharges.csv"]:
    df = pd.read_csv(raw / filename)

    print("\nFILE:", filename)
    print("Shape:", df.shape)
    print(df.head())
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nMissing percentages:")
    print((df.isnull().mean() * 100).round(2))

    print("\nExact duplicate rows:", df.duplicated().sum())

    print("\nFirst 5 rows:")
    print(df.head())
    print("subscribers columns:", pd.read_csv("data/raw/subscribers.csv").columns.tolist())
    print(pd.read_csv("data/raw/subscribers.csv").columns.tolist())
print(pd.read_csv("data/raw/recharges.csv").columns.tolist())