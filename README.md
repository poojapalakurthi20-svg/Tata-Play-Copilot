Tata Play Subscriber Retention & Support Copilot

Part A – Data Cleaning and SQL Analysis

1. Data Generation

- Generated the raw Tata Play datasets using "generate_data.py".
- Generated 2,415 subscribers, 13,055 recharge records, 150 tickets and 5 policy files.

2. Data Cleaning

Subscribers

- Removed exact duplicate rows.
- Standardised city names and spelling.
- Standardised "auto_renew" values to Yes and No.
- Set ages outside 10–100 to missing.
- Kept missing values in age and payment_mode unchanged.

Recharges

- Removed exact duplicate rows.
- Removed recharge records for subscribers who do not exist.
- Converted status values to lowercase.
- Converted recharge amounts to numeric values.
- Rebuilt 364 invalid recharge amounts using the subscriber's monthly recharge amount.
- Parsed recharge dates as dates.

Plans

- Copied the plans table unchanged.

3. Cleaned Data Results

Table| Rows| Columns
Subscribers| 2,400| 17
Recharges| 12,985| 6

Missing values remaining:

- Age: 104
- Payment mode: 114

Auto-renew:

- No: 1,355
- Yes: 1,045

Recharge status:

- Success: 11,442
- Failed: 1,422
- Pending: 121

Total successful recharge amount: INR 6,457,573.

4. Database

The three cleaned tables were stored in "data/tataplay.db" using SQLite.

5. SQL Analysis

Four SQL queries were created in "sql/queries.sql".

- Q1: Revenue by plan using successful recharges and INNER JOIN.
- Q2: Subscribers who never successfully recharged using LEFT JOIN.
- Q3: Subscriber ranking within each city using RANK(), DENSE_RANK() and ROW_NUMBER().
- Q4: Running recharge total for subscriber TP00010.

6. Missing Values

Missing subscriber values were not filled because Part A requires missing values to remain unchanged.S