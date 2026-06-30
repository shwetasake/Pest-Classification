import sqlite3
import pandas as pd 
# Connect to database
conn = sqlite3.connect("/home/mca/SB_Research_Paper/Project/src/swin-b/optuna_results/hitfusenet_search.db")
cursor = conn.cursor()

# Get all table names
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()

# Loop through tables
for table in tables:
    table_name = table[0]
    print(f"\n--- Table: {table_name} ---")

    # Fetch all rows
    cursor.execute(f"SELECT * FROM {table_name}")
    rows = cursor.fetchall()

    # Print column names
    column_names = [description[0] for description in cursor.description]
    print("Columns:", column_names)

    # Print rows
    for row in rows:
        print(row)

    

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table';",
    conn
)

for table in tables['name']:
    df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    df.to_csv(f"{table}.csv", index=False)
    print(f"Exported {table}.csv")

conn.close()