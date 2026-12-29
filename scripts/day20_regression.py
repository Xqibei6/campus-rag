"""Replay public development and retired holdout cases. Never overwrite the baseline."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

from app.service import load_service
from evaluation.retrieval import by_id, read
from scripts.day20_eval import DATA, datasets, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "retired"))
    args = parser.parse_args()
    dev, retired = datasets()
    cases = dev if args.split == "dev" else retired
    os.environ.update(CAMPUS_DENSE_BACKEND="snapshot", CAMPUS_LLM_BACKEND="ollama")
    path = Path("logs") / f"regression-{args.split}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"
    path.parent.mkdir(exist_ok=True)
    print(path, flush=True)
    service = load_service()
    try:
        evaluate(service, cases, by_id(read(DATA / "chunks.jsonl"), "chunk_id"), path)
    finally:
        service.close()


if __name__ == "__main__":
    main()
