# example2.py

from sentence_transformers import SentenceTransformer
import chromadb

# 1) Load embedding model (English-focused, fast)
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2) Sample English documents
documents = [
    "Employees are entitled to 20 days of paid annual leave.",
    "Sick leave can be used when an employee is ill.",
    "Maternity leave lasts for ninety days.",
    "All leave requests must be approved by the manager.",
    "Remote work is allowed two days per week."
]

# 3) Create in-memory vector database
client = chromadb.Client()
collection = client.create_collection(name="company_policies")

# 4) Embed documents
embeddings = model.encode(documents).tolist()

# 5) Store documents + vectors
collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=[f"doc{i}" for i in range(len(documents))]
)

# 6) Ask a question
query = "How many vacation days do employees get?"

# 7) Embed the query
query_embedding = model.encode(query).tolist()

# 8) Vector search
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

# 9) Show results
print("Question:", query)
print("\nTop results:")
for doc in results["documents"][0]:
    print("-", doc)
