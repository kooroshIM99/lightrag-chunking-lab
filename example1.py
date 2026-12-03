# simple_vector_search.py

from sentence_transformers import SentenceTransformer
import chromadb

# 1) Load embedding model (multilingual, works with Persian)
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 2) Some very small Persian texts (documents)
documents = [
    "کارکنان شرکت سالی ۲۰ روز مرخصی دارند",
    "مرخصی استعلاجی برای بیماری استفاده می‌شود",
    "مرخصی زایمان ۹۰ روز است",
    "درخواست مرخصی باید به مدیر ارسال شود"
]

# 3) Create vector database (in memory)
client = chromadb.Client()
collection = client.create_collection(name="demo")

# 4) Convert texts to vectors
embeddings = model.encode(documents).tolist()

# 5) Store vectors + texts
collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=["doc1", "doc2", "doc3", "doc4"]
)

# 6) User question
query = "مرخصی سالانه چند روز است؟"

# 7) Convert question to vector
query_embedding = model.encode(query).tolist()

# 8) Search for the most similar text
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

# 9) Show results
print("Question:", query)
print("Most similar documents:")
for doc in results["documents"][0]:
    print("-", doc)
