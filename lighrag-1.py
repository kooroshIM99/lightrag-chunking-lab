"""
Your first LightRAG script (beginner version).

What this does:
1) Creates a LightRAG instance
2) Inserts one small text
3) Asks one question and prints the answer
4) Calls a separate graph visualizer module
"""

import asyncio
import os
import sys
from pathlib import Path
from functools import partial
from graph_visualizer import visualize_graph

try:
    from lightrag import LightRAG, QueryParam
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc
except ImportError:
    print("LightRAG is not installed.")
    print("Install it with: pip install lightrag-hku")
    sys.exit(1)

# Some LightRAG versions require pipeline status initialization.
# We keep it optional so this script works across versions.
try:
    from lightrag.kg.shared_storage import initialize_pipeline_status
except Exception:
    initialize_pipeline_status = None

WORKING_DIR = Path("./my_first_lightrag")

# Tiny document to index (your first knowledge base content).
TEXT_TO_INSERT = """
The "Midnight Orchid" was a legendary heist operation in 1998 that resulted in the theft of the Blue Star Diamond from the Paris Museum. The police report stated that the mastermind used the alias "The Florist" and left a signature calling card: a dried purple petal. The case went cold when the suspect vanished into Southeast Asia.

In 2023, a new bio-tech startup called "PetalLife" launched in Singapore, promising revolutionary anti-aging creams. The company's CEO is listed as Julian Thorne. Financial audits reveal that PetalLife's initial seed funding came from the auction of a rare blue gemstone on the dark web.

During a recent gala, Julian Thorne was photographed wearing a lapel pin shaped exactly like a purple orchid. Furthermore, an Interpol background check buried in a leaked file suggests that Julian Thorne's birth name was actually Julius Floris.
"""


QUESTION = "Is there a connection between the CEO of PetalLife and the 1998 Paris Museum theft? Explain the evidence linking them based on the text."
LLM_MODEL = "gapgpt-deepseek-v3"
EMBEDDING_MODEL = "text-embedding-3-small"
BASE_URL = "https://api.gapgpt.app/v1"


async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
    # Use GAPGPT as an OpenAI-compatible LLM endpoint.
    if history_messages is None:
        history_messages = []

    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=os.getenv("GAPGPT_API_KEY"),
        base_url=BASE_URL,
        **kwargs,
    )


async def create_rag(api_key: str):
    # Create the folder where LightRAG stores graph/chunks/cache files.
    WORKING_DIR.mkdir(exist_ok=True)

    # Build a custom embedding function that also uses GAPGPT endpoint.
    # openai_embed is already wrapped; use .func to avoid double wrapping.
    custom_embedding = EmbeddingFunc(
        embedding_dim=1536,
        max_token_size=8192,
        func=partial(
            openai_embed.func,
            model=EMBEDDING_MODEL,
            api_key=api_key,
            base_url=BASE_URL,
        ),
    )

    # Build LightRAG with our custom LLM + embedding settings.
    rag = LightRAG(
        working_dir=str(WORKING_DIR),
        embedding_func=custom_embedding,
        llm_model_func=llm_model_func,
    )

    # Required initialization step.
    await rag.initialize_storages()

    # Optional compatibility step for some releases.
    if initialize_pipeline_status is not None:
        await initialize_pipeline_status()

    return rag


async def main():
    # Read key exactly in your preferred style.
    api_key = os.getenv("GAPGPT_API_KEY")
    if not api_key:
        raise ValueError("Set GAPGPT_API_KEY in your environment before running this script.")

    rag = None
    try:
        rag = await create_rag(api_key)

        # 1) Index text into LightRAG
        await rag.ainsert(TEXT_TO_INSERT)

        # 2) Ask a question
        # Modes you can try later: naive, local, global, hybrid
        answer = await rag.aquery(QUESTION, param=QueryParam(mode="hybrid"))

        print("Question:", QUESTION)
        print("\nAnswer:")
        print(answer)
    finally:
        # Clean shutdown for storage backends.
        if rag is not None:
            await rag.finalize_storages()

    # 3) Visualize the generated knowledge graph as an interactive HTML file.
    visualize_graph(
        graphml_path=WORKING_DIR / "graph_chunk_entity_relation.graphml",
        output_html_path=Path("knowledge_graph.html"),
    )


if __name__ == "__main__":
    asyncio.run(main())
