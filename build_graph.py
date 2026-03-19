import pandas as pd
from neo4j import GraphDatabase
from tqdm import tqdm # Progress bar

# --- CONFIGURATION ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password") # Change if you set a different password
DATA_FILE = "D:/datasets/paysim_smart.csv"
BATCH_SIZE = 1000  # Number of rows to send at once
ROW_LIMIT = None  # Limit to 50k rows for development (Set to None for full data)

class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(URI, auth=AUTH)
    
    def close(self):
        self.driver.close()

    def create_indexes(self):
        """Creates a lookup index for speed. CRITICAL step."""
        query = "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Client) REQUIRE p.id IS UNIQUE"
        with self.driver.session() as session:
            session.run(query)
        print("✅ Database Index Created (Speed optimized).")

    def insert_batch(self, batch_data):
        """Inserts a list of rows in one go using UNWIND (Bulk Insert)"""
        query = """
        UNWIND $rows AS row
        MERGE (src:Client {id: row.nameOrig})
        MERGE (dst:Client {id: row.nameDest})
        CREATE (src)-[:TRANSACTED_WITH {
            amount: toFloat(row.amount),
            type: row.type,
            isFraud: toInteger(row.isFraud),
            step: toInteger(row.step)
        }]->(dst)
        """
        with self.driver.session() as session:
            session.run(query, rows=batch_data)

def main():
    print("🚀 Connecting to Neo4j...")
    graph = GraphBuilder()
    
    # 1. Optimize Database
    graph.create_indexes()
    
    # 2. Read CSV (Chunks)
    print(f"📂 Reading {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE, nrows=ROW_LIMIT) # Remove nrows to load EVERYTHING
    
    # 3. Convert to Dictionary List for Neo4j
    # We only need specific columns
    data = df[['nameOrig', 'nameDest', 'amount', 'type', 'isFraud', 'step']].to_dict('records')
    
    total_rows = len(data)
    print(f"📊 Starting Import of {total_rows} transactions...")
    
    # 4. Batch Import
    for i in tqdm(range(0, total_rows, BATCH_SIZE), desc="Uploading Batches"):
        batch = data[i : i + BATCH_SIZE]
        graph.insert_batch(batch)
        
    print("🎉 Import Complete! Your Graph is ready.")
    graph.close()

if __name__ == "__main__":
    main()