"""Change only the system prompt, reusing saved Day 7 user messages verbatim."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import httpx

from app.chains.dense_qa import K, render
from app.ingestion.collect import read_jsonl
from app.llm.ollama import URL, ask, model_info


def validate(records, current):
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("基线为空或含重复题号")
    for r in records:
        for field in ("collection", "embedding_revision"):
            if not r.get(field) or r[field] != records[0][field]:
                raise ValueError(f"基线缺少或混用了不同的 {field}")
        if (r["model"]["digest"] != current["model"]["digest"]
                or r["ollama"] != current["ollama"] or r["options"] != current["options"]):
            raise ValueError(f"{r['id']} 模型、服务版本或生成参数不同")
        if (r["k"] != K or len(r["hits"]) != K
                or r["input"] != render(r["question"], r["hits"])):
            raise ValueError(f"{r['id']} 基线原文与输入不一致")
        if (not r["system"] or r["system"] != records[0]["system"]
                or sha256(r["system"].encode()).hexdigest() != r["prompt_sha256"]):
            raise ValueError("基线系统提示不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    args = parser.parse_args()
    records = [r for path in args.baseline for r in read_jsonl(path)]
    system = args.prompt_file.read_text(encoding="utf-8").strip()
    if not system:
        parser.error("提示词为空")
    with httpx.Client(base_url=URL, trust_env=False, timeout=180) as client:
        metadata = model_info(client)
        validate(records, metadata)
        folder = Path("data/processed/day7")
        folder.mkdir(exist_ok=True, parents=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = folder / f"replay_{stamp}.jsonl"
        print(path, flush=True)
        with path.open("x", encoding="utf-8") as out:
            for old in records:
                response = ask(client, old["input"], system=system)
                new = {**old, **metadata, "system": system, "response": response,
                       "baseline_prompt_sha256": old["prompt_sha256"],
                       "prompt_sha256": sha256(system.encode()).hexdigest()}
                print(json.dumps(new, ensure_ascii=False), file=out, flush=True)
                print(old["id"], response.get("done_reason"), flush=True)


if __name__ == "__main__":
    main()
