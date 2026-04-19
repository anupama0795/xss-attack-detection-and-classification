import sqlite3, os

db_path = r"C:\XSS_FINAL\app.db"

print("DB PATH:", db_path)
print("EXISTS:", os.path.exists(db_path))

conn = sqlite3.connect(db_path)
c = conn.cursor()

print("\nTABLES:")
rows = c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
for r in rows:
    print(" -", r[0])

print("\nROWS IN prediction_history:")
rows = c.execute("SELECT * FROM prediction_history;").fetchall()
for r in rows:
    print(r)

conn.close()
