from sentence_transformers import SentenceTransformer
import chromadb

import re

def chunk_by_headings(text):
    """
    Splits text into chunks using numbered headings like:
    '1. Title', '2. Another Title'
    """
    pattern = r"\n(?=\d+\.\s)"
    sections = re.split(pattern, text.strip())

    chunks = []

    for section in sections:
        lines = section.strip().split("\n")
        if len(lines) < 2:
            continue

        heading = lines[0].strip()
        body = " ".join(line.strip() for line in lines[1:])

        chunk = f"{heading}:\n{body}"
        chunks.append(chunk)

    return chunks

text = """
1. Introduction
This document outlines company policies.

2. Leave Policy
Employees are entitled to 20 days of paid annual leave.
Sick leave may be taken when an employee is ill.

3. Remote Work
Employees may work remotely two days per week.
Manager approval is required.
"""

chunks = chunk_by_headings(text)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks).tolist()

client = chromadb.Client()
collection = client.create_collection(name="pdf_chunks")

collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk{i}" for i in range(len(chunks))]
)

query = "How many vacation days are employees allowed?"

results = collection.query(
    query_embeddings=[model.encode(query).tolist()],
    n_results=1
)

print(results["documents"][0][0])
