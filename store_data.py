import pandas as pd
import sqlite3
from pathlib import Path

# Load cleaned data
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Create database folder
Path("data").mkdir(exist_ok=True)

# Create database connection
conn = sqlite3.connect("data/tataplay.db")

# Store all three tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

print("All three tables stored successfully in data/tataplay.db")

# Close connection
conn.close()