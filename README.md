# CampusRAG

A project for answering questions about university policies with citations.

## Development in WSL

```bash
cd ~/workdir/campus-rag
source .venv/bin/activate
python --version
```

## Data

Place local source documents in `data/raw/`. Git ignores this directory.
The initial evaluation examples are in `evaluation/datasets/sdufe_rag_seed.jsonl`.
Review them against the linked source documents before scoring.

See the [collection guide](docs/data_collection.md) for the public source list,
sample downloads, cache behavior and additional student services and competition questions.

```bash
uv sync --locked
uv run --locked python -m app.ingestion.collect --id cs-transfer-2025
uv run --locked pytest -q
```

See [document parsing and source checks](docs/document_parsing.md) to build a local snapshot from the full collection.

The [chunking experiment](docs/chunking.md) compares 18 configurations and shows how to trace a text segment back to its source.

Use the [BGE-M3 sample](docs/day5_vectors.md) to encode a question and three passages on the local device.

See [local Milvus setup](docs/milvus.md) for Docker Compose, snapshot publishing, metadata filters, NumPy comparisons and restart checks.

## Local question answering

Follow the [local demo setup and Week 1 review](docs/day7_prompt.md) to prepare
the Milvus snapshot and Ollama model. Then ask one question in Chinese from WSL.

```bash
uv run --locked python -m scripts.day7_ask --prompt-file configs/day7_prompt_v2.txt --interactive
```

The terminal shows the answer and five retrieved sources. Check the cited passages
for the correct year, transfer direction and deadline before relying on the answer.

See the [Day 8 retrieval evaluation](docs/day8_retrieval.md) for the dataset split,
evidence annotations, dense baseline metrics and failure analysis.

The [Day 9 BM25 comparison](evaluation/reports/day9_bm25.md) tracks when Chinese
character and bigram retrieval recover evidence missing from the dense top five.

See the [Day 10 hybrid retrieval experiment](evaluation/reports/day10_hybrid.md)
for parallel retrieval, RRF traces, corpus controls and top-five regressions.

The [Day 11 GPU reranking experiment](evaluation/reports/day11_rerank.md)
compares evidence coverage and retrieval latency at different candidate depths.

Day 12 compares [transfer policy filters](evaluation/reports/day12_filters.md)
and [chunk size and overlap](evaluation/reports/day12_chunks.md) in separate experiments.

See the [Day 15 FastAPI guide](docs/day15_api.md) for local retrieval, cited answers,
request limits, and timeout behavior.

Use the [student interface](docs/day16_ui.md) to ask policy questions, read
cited excerpts, and open the original university notices.

The [Day 17 Docker guide](docs/day17_docker.md) runs the student UI, API and Milvus
in a separate Compose project while reusing the host's Ollama service.
