import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
WITH totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        city,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS rank_no
    FROM totals
)
SELECT city, COUNT(*) AS rank_1_count
FROM ranked
WHERE rank_no = 1
GROUP BY city
ORDER BY city
"""

result = pd.read_sql_query(query, conn)
print(result.to_string(index=False))

conn.close()