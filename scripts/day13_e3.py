"""E3 development replay. Compare four policies without re-ranking or resampling C/D."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import httpx

from app.chains.dense_qa import render
from app.chains.evidence import FORMAT, SYSTEM, propose, resolve
from app.chains.transfer_qa import clarify_submission
from app.ingestion.import_snapshot import load_rows
from app.llm.ollama import URL, ask, model_info
from evaluation.retrieval import by_id, development, read
from scripts.day13_evidence import DATA, variants

BASIC = "请根据所给资料用中文简洁回答学生的问题，在相应结论后用[编号]引用资料。"
STRICT = BASIC + """
严格依据提供的原文，禁止编造。只使用符合年级、学院、转入转出方向和办理事项的资料。
注意用户限定的文件。条件不足时请追问，不要擅自假设。不同范围的政策不算冲突。
复合问题逐项作答，只回答有依据的部分。材料不足时明确说明无法确定什么及缺少的依据。
只引用支持对应结论的资料，不要将相近概念混用。"""


def visible_refs(answer, n):
    """Report literal bracket IDs only. Missing citations require separate review."""
    ids = [int(i) for i in re.findall(r"\[\s*(\d+)\s*\]", answer)]
    return {"ids": ids, "invalid": [i for i in ids if not 1 <= i <= n]}


def compare(question, hits, client):
    prompt = render(question, hits)
    groups = {}
    for name, system in (("A", BASIC), ("B", STRICT)):
        raw = ask(client, prompt, system=system)
        groups[name] = {"answer": raw["message"]["content"], "stop": raw.get("done_reason"),
                        "prompt_tokens": raw.get("prompt_eval_count"),
                        "output_tokens": raw.get("eval_count")}

    clarification = clarify_submission(question, hits)
    if clarification is not None:
        groups.update(C=clarification.copy(), D=clarification.copy())
    else:
        drafts = propose(question, hits, client)
        for name in ("C", "D"):
            groups[name] = resolve(question, hits, drafts, verify_citations=name == "D")
    for group in groups.values():
        group["refs"] = visible_refs(group["answer"], len(hits))
    return {"question": question, "ids": [h["id"] for h in hits],
            "input_sha256": sha256(prompt.encode()).hexdigest(), "groups": groups}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filters", type=Path)
    args = parser.parse_args()
    raw = args.filters.read_bytes()
    records = by_id(json.loads(raw)["results"])
    cases = by_id(development())
    chunks = by_id(read(DATA / "chunks.jsonl"), "chunk_id")
    rows = by_id(load_rows(), "chunk_id")
    folder = DATA / "day13"
    folder.mkdir(exist_ok=True)
    path = folder / datetime.now(timezone.utc).strftime("e3_%Y%m%dT%H%M%S%fZ.json")
    with httpx.Client(base_url=URL, timeout=120) as client:
        config = model_info(client)
        outputs = {}
        for name, question, ids in variants(cases, records, chunks):
            hits = [{"id": k, "entity": rows[k]} for k in ids]
            outputs[name] = compare(question, hits, client)
            print(name, flush=True)
        if config != model_info(client):
            raise RuntimeError("回放期间模型配置变化")
    with path.open("x") as f:
        json.dump({"config": config, "filters": args.filters.name,
                   "filters_sha256": sha256(raw).hexdigest(),
                   "prompts": {"A": BASIC, "B": STRICT, "CD": SYSTEM, "schema": FORMAT},
                   "outputs": outputs}, f, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
