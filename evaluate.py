"""
Evaluate LightRAG answers using a generated RAGAS testset.

Run (ai_agent env):
  GAPGPT_API_KEY="..." /Users/apple/miniconda3/envs/ai_agent/bin/python evaluate.py
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import os
from functools import partial
from pathlib import Path

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall
from ragas.metrics._faithfulness import faithfulness
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


BASE_URL = "https://api.gapgpt.app/v1"
EMBEDDING_MODEL = "text-embedding-3-small"

# Model for generating LightRAG answers
LIGHTRAG_LLM_MODEL = "gpt-4o-mini"

# Model for RAGAS judging
JUDGE_LLM_MODEL = "gpt-4o-mini"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on LightRAG outputs.")
    parser.add_argument("--workdir", default="my_lightrag_paper", help="LightRAG working dir.")
    parser.add_argument(
        "--testset-path",
        default="ragas_outputs/ragas_testset.csv",
        help="Path to ragas_testset.csv",
    )
    parser.add_argument(
        "--mode",
        default="hybrid",
        choices=["local", "global", "hybrid", "naive", "mix", "bypass"],
        help="LightRAG query mode used to answer questions.",
    )
    parser.add_argument(
        "--output-csv",
        default="final_report_card.csv",
        help="Per-question evaluation output file.",
    )
    parser.add_argument(
        "--output-answers-csv",
        default="lightrag_answers_for_eval.csv",
        help="Saved Q/A + contexts used for evaluation.",
    )
    return parser.parse_args()


def parse_reference_contexts(raw_value) -> list[str]:
    if raw_value is None:
        return []

    text = str(raw_value).strip()
    if not text:
        return []

    # ragas_testset.csv stores reference_contexts as a stringified Python list.
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            out = [str(x).strip() for x in parsed if str(x).strip()]
            return out
    except Exception:
        pass

    return [text]


def make_lightrag_llm_func(model_name: str):
    async def _llm(prompt, system_prompt=None, history_messages=None, **kwargs):
        if history_messages is None:
            history_messages = []
        return await openai_complete_if_cache(
            model_name,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=os.getenv("GAPGPT_API_KEY"),
            base_url=BASE_URL,
            **kwargs,
        )

    return _llm


async def collect_lightrag_answers(
    df: pd.DataFrame,
    workdir: Path,
    query_mode: str,
    api_key: str,
) -> tuple[list[str], list[list[str]]]:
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

    rag = LightRAG(
        working_dir=str(workdir),
        embedding_func=custom_embedding,
        llm_model_func=make_lightrag_llm_func(LIGHTRAG_LLM_MODEL),
    )
    await rag.initialize_storages()

    answers: list[str] = []
    contexts: list[list[str]] = []

    try:
        total = len(df)
        for idx, row in df.iterrows():
            q = str(row["user_input"]).strip()
            print(f"[Answer {idx + 1}/{total}] {q}")

            answer = await rag.aquery(
                q,
                param=QueryParam(
                    mode=query_mode,
                    enable_rerank=False,  # avoids rerank warnings/noise when no reranker is configured
                ),
            )
            answers.append("" if answer is None else str(answer))

            # For GraphRAG evaluation, use testset reference_contexts as proxy contexts.
            # This follows the same approach you outlined in your message.
            contexts.append(parse_reference_contexts(row.get("reference_contexts")))
    finally:
        await rag.finalize_storages()

    return answers, contexts


def run() -> None:
    args = parse_args()
    api_key = os.getenv("GAPGPT_API_KEY")
    if not api_key:
        raise ValueError("Set GAPGPT_API_KEY in your environment before running this script.")

    testset_path = Path(args.testset_path)
    if not testset_path.exists():
        raise FileNotFoundError(f"Testset file not found: {testset_path}")

    print("[1/3] Loading RAGAS testset...")
    df = pd.read_csv(testset_path)
    required = {"user_input", "reference"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in testset: {sorted(missing)}")

    print(f"Loaded {len(df)} questions from: {testset_path}")

    print("\n[2/3] Getting answers from LightRAG...")
    answers, contexts = asyncio.run(
        collect_lightrag_answers(
            df=df,
            workdir=Path(args.workdir),
            query_mode=args.mode,
            api_key=api_key,
        )
    )

    eval_data = {
        "user_input": df["user_input"].astype(str).tolist(),
        "response": answers,
        "retrieved_contexts": contexts,
        "reference": df["reference"].fillna("").astype(str).tolist(),
    }
    eval_dataset = Dataset.from_dict(eval_data)

    answers_out = pd.DataFrame(
        {
            "user_input": eval_data["user_input"],
            "response": eval_data["response"],
            "retrieved_contexts": [str(x) for x in eval_data["retrieved_contexts"]],
            "reference": eval_data["reference"],
        }
    )
    answers_out.to_csv(args.output_answers_csv, index=False)
    print(f"Saved answers/contexts to: {Path(args.output_answers_csv).resolve()}")

    print("\n[3/3] Running RAGAS evaluation...")
    judge_llm = ChatOpenAI(
        model=JUDGE_LLM_MODEL,
        temperature=0,
        api_key=api_key,
        base_url=BASE_URL,
    )
    judge_embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
        base_url=BASE_URL,
    )

    result = evaluate(
        eval_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=False,
    )

    print("\n=== Final Scorecard ===")
    print(result)

    result_df = result.to_pandas()
    result_df.to_csv(args.output_csv, index=False)
    print(f"Saved per-question report to: {Path(args.output_csv).resolve()}")


if __name__ == "__main__":
    run()
