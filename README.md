![LightRAG & Chunking Lab: architecture overview](docs/assets/overview.svg)

# LightRAG & Chunking Lab

**Follow a document from chunking experiments to a queryable graph and a per-question RAG report.**

Python · LightRAG · Chroma · Docling · RAGAS · Graph Visualization

A collection of retrieval experiments spanning fixed examples, heading and semantic chunking, metadata-aware retrieval, knowledge graphs, and a LightRAG PDF workflow. The larger scripts connect document conversion, graph-based retrieval, synthetic question generation, and RAGAS evaluation.

This is an experimental notebook-style code collection expressed as Python scripts. It is useful for studying the tradeoffs; it is not a single packaged production retrieval service.

## Workflow

```mermaid
flowchart TD
  Document[Input document or PDF] --> Extract[Docling with PDF-text fallback]
  Extract --> Markdown[Markdown content]
  Markdown --> Chunk[Chunking and metadata experiments]
  Chunk --> Vector[Vector retrieval examples]
  Markdown --> LightRAG[LightRAG ingestion and query]
  LightRAG --> Graph[GraphML and browser visualization]
  Markdown --> Questions[Synthetic question set]
  Questions --> Evaluate[Per-question RAGAS evaluation]
  LightRAG --> Evaluate
```

## Experiment map

| Script | Focus |
| --- | --- |
| [example1.py](example1.py), [example2.py](example2.py) | Sentence embeddings and Chroma retrieval examples. |
| [Heading chunking](example3%28chunkingByHeading%29.py) | Split text by document headings. |
| [Metadata retrieval](example4%28withMetaData%29.py) | Metadata filters and query-specific retrieval. |
| [Recursive splitting](example6%28autochunk_withLangChainLibrary%29.py) | Recursive text splitting. |
| [Semantic chunking](example7%28autochunk-semantic%29.py) | Embedding-based chunk boundaries. |
| [Markdown splitting](example8%28markdown%29.py) | Preserve document header structure. |
| [lightrag-2.py](lightrag-2.py) | PDF conversion, LightRAG, graph output, and optional synthetic questions. |
| [evaluate.py](evaluate.py) | Query the stored graph and evaluate answers. |
| [graph_visualizer.py](graph_visualizer.py) | Convert a graph to an interactive HTML view. |

## Reference environment

The inspected local Python 3.11 environment contains `lightrag-hku 1.4.9.11`, `ragas 0.4.3`, `langchain-openai 1.5.0`, `docling 2.74.0`, `pypdf 6.5.0`, `networkx 3.6.1`, and `pyvis 0.3.2`. The release provides these inspected versions in `requirements.txt`; this is a reference environment rather than a fully resolved lockfile. Some evaluation code imports version-sensitive RAGAS internals.

The main workflow imports the LightRAG, LangChain OpenAI, PDF conversion, graph-visualization, pandas, and datasets packages. The smaller examples additionally use Chroma, sentence-transformers, LangChain text splitters, or experimental semantic chunking. Install the reference environment with `python -m pip install -r requirements.txt`, or install only the dependencies for the experiment being used and record the resolved environment.

## Run the PDF workflow

Set `GAPGPT_API_KEY` in the environment. The current scripts configure the endpoint and model constants in source (`BASE_URL`, `LLM_MODEL`, and `EMBEDDING_MODEL`); change those deliberately when switching providers.

```bash
python lightrag-2.py \
  --pdf path/to/authorized-document.pdf \
  --markdown-out document.md \
  --workdir my_lightrag_paper \
  --question "What are the document's main contributions?" \
  --skip-ragas
```

The ingestion/query step makes model and embedding requests. Omit `--skip-ragas` only when synthetic question generation is intended. The default example document in the local workspace is *Attention Is All You Need*; an external document is an input artifact, not software authored by this project.

Evaluate an existing graph and question set:

```bash
python evaluate.py \
  --workdir my_lightrag_paper \
  --testset-path ragas_outputs/ragas_testset.csv \
  --mode hybrid \
  --output-csv final_report_card.csv
```

This command calls models for retrieval answers and evaluation. It is not an offline CSV-only check.

## Saved evaluation, with its limits

The saved `final_report_card.csv` contains **6 examples**. Means over its six finite rows are:

| Metric | Mean |
| --- | ---: |
| Faithfulness | 0.444 |
| Answer relevancy | 0.866 |
| Context precision | 1.000 |
| Context recall | 1.000 |

This tiny, document-specific, model-judged set does not establish a general retrieval score or a controlled chunking comparison. High context scores do not establish faithful answers; the recorded faithfulness result makes that distinction visible. The example scripts are alternatives to explore, not completed benchmark ablations.

## Verification and attribution

**Documentation audit — 2026-12-03:** all 13 non-scratch Python scripts parsed successfully. Syntax checking does not validate dependency imports, reproduce the saved evaluation, or verify graph contents. No paid model run was repeated.

[LightRAG](https://github.com/HKUDS/LightRAG) provides the graph-retrieval framework; [RAGAS](https://github.com/vibrantlabsai/ragas) provides the evaluation framework. This project's work is the integration scripts, chunking examples, graph visualization, and recorded experiment analysis.
