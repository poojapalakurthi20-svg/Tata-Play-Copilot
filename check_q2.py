import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT COUNT(*) AS total
FROM subscribers s
LEFT JOIN recharges r
ON s.subscriber_id = r.subscriber_id
AND r.status = 'success'
WHERE r.recharge_id IS NULL
"""

result = pd.read_sql_query(query, conn)
print(result)

conn.close()