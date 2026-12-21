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
