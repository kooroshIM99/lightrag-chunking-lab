# example4_semantic_chunking.py

from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings 
# Note: You need a real embedding model here. 
# Semantic chunking REQUIRES embeddings to decide where to cut.

# 1. Setup the Embedding Model
# (Using OpenAI for demo, but works with the model you used earlier too)
embeddings = OpenAIEmbeddings() 

# 2. Create the "Smart" Splitter
# breakpoint_threshold_type="percentile": 
# It looks for "spikes" in difference between sentences. 
# If the difference is in the top 5%, it cuts there.
splitter = SemanticChunker(
    embeddings, 
    breakpoint_threshold_type="percentile"
)

# 3. Text with distinct topic shifts
text = """
The Python programming language was created by Guido van Rossum. 
It emphasizes code readability and allows developers to express concepts in fewer lines of code.

Speaking of food, Pizza is a savory dish of Italian origin. 
It consists of a round, flattened base of leavened wheat-based dough.
"""

# 4. Split
docs = splitter.create_documents([text])

# 5. Result
for i, doc in enumerate(docs):
    print(f"--- Chunk {i+1} ---")
    print(doc.page_content)
    
# EXPECTED OUTPUT:
# Chunk 1: Contains only the Python sentences.
# Chunk 2: Contains only the Pizza sentences.
# (The Recursive splitter would have mixed them if the char count was wrong!)