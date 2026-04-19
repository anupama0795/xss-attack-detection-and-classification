import sqlite3
import os

db_path = r"C:\XSS_FINAL\app.db"

print("DB EXISTS:", os.path.exists(db_path))

conn = sqlite3.connect(db_path)
c = conn.cursor()

print("\nTABLES:")
try:
    tables = c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    print(tables)
except Exception as e:
    print("Error loading tables:", e)

print("\nROWS IN prediction_history:")
try:
    rows = c.execute("SELECT * FROM prediction_history;").fetchall()
    print(rows)
except Exception as e:
    print("ERROR:", e)

conn.close()
