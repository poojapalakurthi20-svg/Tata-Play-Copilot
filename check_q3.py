import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT *
FROM (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge,
        RANK() OVER (
            PARTITION BY s.city
            ORDER BY SUM(r.amount_inr) DESC
        ) AS rank_no,
        DENSE_RANK() OVER (
            PARTITION BY s.city
            ORDER BY SUM(r.amount_inr) DESC
        ) AS dense_rank_no,
        ROW_NUMBER() OVER (
            PARTITION BY s.city
            ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id
        ) AS row_no
    FROM subscribers s
    JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
WHERE city = 'Kolkata'
ORDER BY row_no
LIMIT 4
"""

result = pd.read_sql_query(query, conn)
print(result.to_string(index=False))

conn.close()