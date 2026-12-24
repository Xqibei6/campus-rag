"""Record Day 7 control answers with just one question and no retrieved evidence."""

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx

from app.ingestion.collect import read_jsonl
from app.llm.ollama import URL, ask, model_info

QUESTIONS = ("T01", "T03", "T06")


def main():
    cases = read_jsonl(Path("evaluation/datasets/sdufe_rag_seed.jsonl"))
    questions = {c["id"]: c["question"] for c in cases}
    with httpx.Client(base_url=URL, trust_env=False, timeout=180) as client:
        metadata = model_info(client)
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder = Path("data/processed/day7")
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"no_context_{now}.jsonl"
        print(path, flush=True)
        with path.open("x", encoding="utf-8") as output:
            for qid in QUESTIONS:
                question = questions[qid]
                response = ask(client, question)
                record = {"id": qid, "question": question, **metadata, "response": response}
                print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
                print(qid, question, response["message"]["content"],
                      response.get("done_reason"), sep="\n", flush=True)


if __name__ == "__main__":
    main()
