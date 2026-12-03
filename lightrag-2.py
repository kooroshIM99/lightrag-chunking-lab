"""
LightRAG development script (v2):
1) Convert PDF -> Markdown using Docling
2) Insert Markdown into LightRAG and ask one question
3) Generate a RAGAS testset from the same document

Recommended run interpreter:
  /Users/apple/miniconda3/envs/ai_agent/bin/python lightrag-2.py
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

from graph_visualizer import visualize_graph

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

# Some LightRAG versions require this optional init.
try:
    from lightrag.kg.shared_storage import initialize_pipeline_status
except Exception:
    initialize_pipeline_status = None


# OpenAI-compatible endpoint (GAPGPT in your project)
BASE_URL = "https://api.gapgpt.app/v1"
LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Docling + LightRAG + RAGAS dev pipeline.")
    parser.add_argument("--pdf", default="Attention Is All You Need.pdf", help="Input PDF path.")
    parser.add_argument(
        "--markdown-out",
        default="attention_is_all_you_need.md",
        help="Markdown output file path.",
    )
    parser.add_argument(
        "--workdir",
        default="my_lightrag_paper",
        help="LightRAG working directory.",
    )
    parser.add_argument(
        "--question",
        default="What is the main contribution of the Transformer model in this paper?",
        help="Question to ask LightRAG.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip RAGAS testset generation.",
    )
    parser.add_argument(
        "--skip-lightrag",
        action="store_true",
        help="Skip LightRAG ingest/query and graph creation.",
    )
    parser.add_argument(
        "--testset-size",
        type=int,
        default=6,
        help="Number of synthetic Q/A samples to generate with RAGAS.",
    )
    parser.add_argument(
        "--max-testset-chunks",
        type=int,
        default=18,
        help="Max chunks from markdown passed to RAGAS generator.",
    )
    parser.add_argument(
        "--docling-timeout-sec",
        type=int,
        default=90,
        help="Max seconds to wait for Docling before fallback.",
    )
    parser.add_argument(
        "--docling-max-pages",
        type=int,
        default=0,
        help="If > 0, convert only first N pages with Docling (dev speed).",
    )
    return parser.parse_args()


DOCLING_HELPER_CODE = r"""
import sys
from pathlib import Path

pdf_path = sys.argv[1]
max_pages = int(sys.argv[2])
markdown_tmp_path = Path(sys.argv[3])
error_tmp_path = Path(sys.argv[4])

try:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    convert_kwargs = {"raises_on_error": False}
    if max_pages > 0:
        convert_kwargs["max_num_pages"] = max_pages

    result = converter.convert(pdf_path, **convert_kwargs)
    markdown_text = ""
    if getattr(result, "document", None) is not None:
        markdown_text = result.document.export_to_markdown()

    if markdown_text and markdown_text.strip():
        markdown_tmp_path.write_text(markdown_text, encoding="utf-8")
    else:
        status_text = str(getattr(result, "status", "unknown"))
        error_tmp_path.write_text(
            f"Docling did not produce markdown (status: {status_text}).",
            encoding="utf-8",
        )
except Exception as exc:
    error_tmp_path.write_text(f"Docling conversion failed: {exc}", encoding="utf-8")
"""


def convert_pdf_to_markdown(
    pdf_path: Path,
    markdown_path: Path,
    docling_timeout_sec: int,
    docling_max_pages: int,
) -> str:
    """
    Convert PDF to Markdown with Docling.
    If Docling fails on this machine/PDF, fallback to pypdf text extraction.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"\n[1/4] Converting PDF -> Markdown with Docling: {pdf_path}")

    # First try Docling as requested.
    markdown_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".md")
    error_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
    markdown_tmp_path = Path(markdown_tmp.name)
    error_tmp_path = Path(error_tmp.name)
    markdown_tmp.close()
    error_tmp.close()

    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                DOCLING_HELPER_CODE,
                str(pdf_path),
                str(docling_max_pages),
                str(markdown_tmp_path),
                str(error_tmp_path),
            ],
            check=False,
            timeout=docling_timeout_sec,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        markdown_text = markdown_tmp_path.read_text(encoding="utf-8").strip()
        if markdown_text:
            markdown_path.write_text(markdown_text, encoding="utf-8")
            print(f"Docling conversion succeeded. Markdown saved to: {markdown_path.resolve()}")
            return markdown_text

        error_msg = error_tmp_path.read_text(encoding="utf-8").strip()
        if error_msg:
            print(error_msg)
        else:
            print("Docling did not produce markdown.")
        print("Falling back to pypdf text extraction.")
    except subprocess.TimeoutExpired:
        print(f"Docling timed out after {docling_timeout_sec}s; falling back to pypdf.")
    finally:
        markdown_tmp_path.unlink(missing_ok=True)
        error_tmp_path.unlink(missing_ok=True)

    # Fallback so the learning flow can continue even when Docling fails locally.
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    lines = [f"# {pdf_path.stem}", "", "_Fallback extraction using pypdf._", ""]
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        lines.append(f"## Page {i}")
        lines.append("")
        lines.append(text)
        lines.append("")

    markdown_text = "\n".join(lines).strip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    print(f"Fallback markdown saved to: {markdown_path.resolve()}")
    return markdown_text


async def lightrag_llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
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


async def run_lightrag(markdown_text: str, question: str, working_dir: Path, api_key: str) -> str:
    """
    Insert markdown into LightRAG, run one query, return answer.
    """
    print(f"\n[2/4] Running LightRAG in: {working_dir}")
    working_dir.mkdir(parents=True, exist_ok=True)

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
        working_dir=str(working_dir),
        embedding_func=custom_embedding,
        llm_model_func=lightrag_llm_model_func,
    )

    await rag.initialize_storages()
    if initialize_pipeline_status is not None:
        await initialize_pipeline_status()

    try:
        await rag.ainsert(markdown_text)
        answer = await rag.aquery(question, param=QueryParam(mode="hybrid"))
    finally:
        await rag.finalize_storages()

    print("LightRAG question:")
    print(question)
    print("\nLightRAG answer:")
    print(answer)

    return answer


def generate_ragas_testset(
    markdown_text: str,
    output_dir: Path,
    api_key: str,
    testset_size: int,
    max_testset_chunks: int,
) -> None:
    """
    Generate synthetic Q/A testset from document text with RAGAS.
    """
    print(f"\n[3/4] Generating RAGAS testset (size={testset_size})")

    from langchain_core.documents import Document
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from ragas.testset import TestsetGenerator

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,
        chunk_overlap=200,
    )
    docs = splitter.create_documents(
        [markdown_text],
        metadatas=[{"source": "attention_is_all_you_need"}],
    )
    docs = docs[:max_testset_chunks]
    if not docs:
        raise ValueError("No chunks were created for RAGAS testset generation.")

    # RAGAS works through LangChain wrappers.
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        api_key=api_key,
        base_url=BASE_URL,
    )
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
        base_url=BASE_URL,
    )

    generator = TestsetGenerator.from_langchain(llm=llm, embedding_model=embeddings)
    testset = generator.generate_with_langchain_docs(
        documents=docs,
        testset_size=testset_size,
        raise_exceptions=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ragas_testset.csv"
    jsonl_path = output_dir / "ragas_testset.jsonl"

    testset.to_csv(csv_path)
    testset.to_jsonl(jsonl_path)

    print(f"RAGAS testset saved to: {csv_path.resolve()}")
    print(f"RAGAS testset saved to: {jsonl_path.resolve()}")


async def main() -> None:
    args = parse_args()

    api_key = os.getenv("GAPGPT_API_KEY")
    if not api_key:
        raise ValueError("Set GAPGPT_API_KEY in your environment before running this script.")

    pdf_path = Path(args.pdf)
    markdown_path = Path(args.markdown_out)
    workdir = Path(args.workdir)

    markdown_text = convert_pdf_to_markdown(
        pdf_path=pdf_path,
        markdown_path=markdown_path,
        docling_timeout_sec=args.docling_timeout_sec,
        docling_max_pages=args.docling_max_pages,
    )

    if not args.skip_lightrag:
        try:
            await run_lightrag(
                markdown_text=markdown_text,
                question=args.question,
                working_dir=workdir,
                api_key=api_key,
            )

            print("\n[4/4] Building graph visualization HTML")
            visualize_graph(
                graphml_path=workdir / "graph_chunk_entity_relation.graphml",
                output_html_path=Path("knowledge_graph_v2.html"),
            )
        except Exception as exc:
            print(f"\nLightRAG step failed: {exc}")
    else:
        print("\n[2/4] LightRAG step skipped (--skip-lightrag)")

    if not args.skip_ragas:
        try:
            if args.skip_lightrag:
                print("\n[3/4] Running RAGAS directly on markdown chunks")
            generate_ragas_testset(
                markdown_text=markdown_text,
                output_dir=Path("ragas_outputs"),
                api_key=api_key,
                testset_size=args.testset_size,
                max_testset_chunks=args.max_testset_chunks,
            )
        except Exception as exc:
            print(f"\nRAGAS testset generation failed: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
