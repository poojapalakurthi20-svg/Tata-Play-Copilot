import sqlite3
from pathlib import Path
import pandas as pd

# Connect to database
conn = sqlite3.connect("data/tataplay.db")

# Read SQL queries
sql_text = Path("sql/queries.sql").read_text()

# Split and run the four queries
queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

for i, query in enumerate(queries, start=1):
    print(f"\nQUERY {i} RESULTS")
    result = pd.read_sql_query(query, conn)
    print(result.to_string(index=False))

# Verify Q1 using pandas groupby
print("\nQ1 GROUPBY VERIFICATION")

recharges = pd.read_sql_query(
    "SELECT * FROM recharges WHERE status = 'success'",
    conn
)
subscribers = pd.read_sql_query(
    "SELECT subscriber_id, plan_id FROM subscribers",
    conn
)
plans = pd.read_sql_query(
    "SELECT plan_id, plan_name FROM plans",
    conn
)

merged = recharges.merge(subscribers, on="subscriber_id")
merged = merged.merge(plans, on="plan_id")

check = merged.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_recharge=("amount_inr", "mean"),
    subscriber_count=("subscriber_id", "nunique")
).sort_values("total_revenue", ascending=False)

print(check)

conn.close()