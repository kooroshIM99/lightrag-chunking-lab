import os

# example_graphrag_1.py
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

api_key = os.getenv("GAPGPT_API_KEY")
if not api_key:
    raise ValueError("Set GAPGPT_API_KEY in your environment before running this script.")

llm = ChatOpenAI(
    model="gapgpt-deepseek-v3",
    temperature=0,
    api_key=api_key,
    base_url="https://api.gapgpt.app/v1",
)

# 1. The "Graph Extractor" Prompt
# We force the LLM to output structured "Triples"
graph_prompt = PromptTemplate.from_template(
    """
    You are a data scientist. Extract information from the text below into a list of Triples.
    Format: (Subject, Relation, Object)
    
    Text: {text}
    
    Triples:
    """
)

text = """
Vertex Industries was founded by Marcus Thorne in 1995. 
In 2021, Vertex Industries acquired Cobalt AI for $2 billion. 
Cobalt AI was originally a spin-off from Zenith University, led by Dr. Elena Vance.
Surprisingly, Dr. Elena Vance is the estranged daughter of Marcus Thorne.
In 2023, Zenith University sued Vertex Industries over the Cobalt AI patent rights.
"""
# 2. Run the Extractor
chain = graph_prompt | llm
response = chain.invoke({"text": text})

print("--- Extracted Graph Data ---")
print(response.content)
