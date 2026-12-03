# graph_rag_neo4j_insert.py

import os
from neo4j import GraphDatabase

# 1. Connection Details (From your Docker command)
URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.getenv("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"])

# 2. Your Extracted Tuples (The "Facts")
tuples = [
    ("Vertex Industries", "founded by", "Marcus Thorne"),
    ("Vertex Industries", "founded in", "1995"),
    ("Vertex Industries", "acquired", "Cobalt AI"),
    ("Cobalt AI", "spin-off from", "Zenith University"),
    ("Cobalt AI", "led by", "Dr. Elena Vance"),
    ("Dr. Elena Vance", "daughter of", "Marcus Thorne"),
    ("Dr. Elena Vance", "estranged from", "Marcus Thorne"),
    ("Zenith University", "sued", "Vertex Industries")
]

# 3. The Cypher Query (The "SQL" of Graphs)
# It takes a batch of data and unzips it.
insert_query = """
UNWIND $data AS row
MERGE (source:Entity {name: row[0]})
MERGE (target:Entity {name: row[2]})
MERGE (source)-[:RELATIONSHIP {type: row[1]}]->(target)
"""

def add_graph_data(tx, data):
    tx.run(insert_query, data=data)

# 4. Execute Insertion
with GraphDatabase.driver(URI, auth=AUTH) as driver:
    with driver.session() as session:
        # We transform tuple list into list of lists for Neo4j
        formatted_data = [[t[0], t[1], t[2]] for t in tuples]
        session.execute_write(add_graph_data, formatted_data)
        print("Graph Data Inserted Successfully!")