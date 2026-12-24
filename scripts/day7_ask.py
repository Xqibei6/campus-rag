"""Run the dense baseline with a learner-provided system prompt and selected dev IDs."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import httpx
from pymilvus import MilvusClient

from app.chains.dense_qa import K, build_chain
from app.ingestion.collect import read_jsonl
from app.ingestion.import_snapshot import active_collection
from app.llm.ollama import URL, model_info
from app.retrieval.embedding import DenseEncoder, REVISION
from app.retrieval.milvus_store import LIVE, URI


def select_questions(ids):
    questions = {}
    for path in sorted(Path("evaluation/datasets").glob("sdufe_*seed.jsonl")):
        for case in read_jsonl(path):
            if case["id"] in questions:
                raise ValueError("题库 ID 重复")
            questions[case["id"]] = case["question"]
    if len(ids) != len(set(ids)) or not ids or any(i not in questions for i in ids):
        raise ValueError("请指定不重复的开发题 ID")
    return {i: questions[i] for i in ids}


def demo(chain, question):
    """Run one live question without logging it to the evaluation directory."""
    if not question.strip():
        raise ValueError("问题为空")
    record = chain.invoke(question.strip())
    response = record["response"]
    print(response["message"]["content"])
    if response.get("done_reason") == "length":
        print("注意，回答已达到输出长度上限。")
    print("\n检索候选（编号供核对，引用尚未自动校验）")
    for i, hit in enumerate(record["hits"], 1):
        source = hit["entity"]["citation"]
        print(f"[{i}] {source['title']}", " / ".join(source["sections"]))
        print(source["url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt-file", type=Path)
    mode.add_argument("--evidence-only", action="store_true", help="只传入问题和原文，保留模型默认提示")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--id", nargs="+", default=["T01", "T03", "T06"])
    source.add_argument("--interactive", action="store_true",
                        help="从终端读取一个问题，不保存到评测文件")
    args = parser.parse_args()
    if args.interactive:
        question = input("请输入校园政策问题 > ").strip()
        if not question:
            parser.error("问题为空")
    else:
        questions = select_questions(args.id)
    system = None if args.evidence_only else args.prompt_file.read_text(encoding="utf-8").strip()
    if system == "":
        parser.error("提示词不能为空")
    with httpx.Client(base_url=URL, trust_env=False, timeout=180) as client:
        metadata = model_info(client)
        db = MilvusClient(uri=URI, timeout=8)
        try:
            collection = active_collection(db, LIVE)
            if not collection:
                raise RuntimeError("找不到当前知识库别名")
            chain = build_chain(DenseEncoder(), db, client, system)
            if args.interactive:
                demo(chain, question)
                return
            run = {**metadata, "collection": collection, "embedding_revision": REVISION,
                   "k": K, "prompt_sha256": sha256(system.encode()).hexdigest() if system else None}
            folder = Path("data/processed/day7")
            folder.mkdir(exist_ok=True, parents=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            label = "evidence_only" if args.evidence_only else "dense"
            path = folder / f"{label}_{stamp}.jsonl"
            print(path, flush=True)
            with path.open("x", encoding="utf-8") as output:
                for qid, question in questions.items():
                    record = chain.invoke(question)
                    if active_collection(db, LIVE) != collection:
                        raise RuntimeError("评测时知识库版本发生变化，请复核本次结果")
                    print(json.dumps({"id": qid, **run, **record}, ensure_ascii=False),
                          file=output, flush=True)
                    print(qid, question, record["response"]["message"]["content"], sep="\n")
                    for i, hit in enumerate(record["hits"], 1):
                        print(f"[{i}] {hit['entity']['source_id']} {hit['id'][:10]}")
                    print("结束原因", record["response"].get("done_reason"), flush=True)
        finally:
            db.close()


if __name__ == "__main__":
    main()
