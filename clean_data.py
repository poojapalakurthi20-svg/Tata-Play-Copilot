import pandas as pd
from pathlib import Path
import shutil

# Folder paths
raw = Path("data/raw")
clean = Path("data/clean")
clean.mkdir(parents=True, exist_ok=True)

# Load raw data
subscribers = pd.read_csv(raw / "subscribers.csv")
recharges = pd.read_csv(raw / "recharges.csv")

# CLEAN SUBSCRIBERS

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_map = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "newdelhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

city_values = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "", regex=True)
)

subscribers["city"] = city_values.map(city_map)

# Standardise auto_renew
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

# Replace ages outside 10-100 with missing values
subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# Convert monthly recharge to numeric
subscribers["monthly_recharge_inr"] = pd.to_numeric(
    subscribers["monthly_recharge_inr"],
    errors="coerce"
)

# CLEAN RECHARGES

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove unknown subscribers
valid_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# Convert status to lowercase
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Find amounts that cannot be converted
invalid_amounts = recharges["amount_inr"].isna()
rebuilt_count = invalid_amounts.sum()

# Rebuild amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# SAVE CLEAN FILES

subscribers.to_csv(
    clean / "subscribers.csv", index=False
)

recharges.to_csv(
    clean / "recharges.csv", index=False
)

# Copy plans unchanged
shutil.copy2(
    raw / "plans.csv",
    clean / "plans.csv"
)

# DISPLAY RESULTS

print("\nSUBSCRIBER RESULTS")
print("Rows:", len(subscribers))
print("City counts:")
print(subscribers["city"].value_counts())

print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())

print("\nChurned subscribers:", subscribers["churned"].sum())

print("\nRECHARGE RESULTS")
print("Rows:", len(recharges))
print("Amounts rebuilt:", rebuilt_count)
print("\nStatus counts:")
print(recharges["status"].value_counts())

successful_total = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print("\nSuccessful recharge total:", successful_total)

print("\nAll three clean CSV files saved in data/clean/")