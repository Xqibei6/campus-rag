"""One-shot supplementary evaluation. Never overwrite the original run."""
import json
import os

from app.service import load_service
from evaluation.retrieval import ROOT, by_id, check_annotations, check_split, read
from scripts.day20_eval import DATA, datasets, evaluate, manifest


def main():
    dev, retired = datasets()
    cases = read(ROOT / "day20_5_probe.jsonl")
    check_split(dev + retired, cases)
    check_annotations(cases, read(DATA / "documents.jsonl"))
    os.environ.update(CAMPUS_DENSE_BACKEND="snapshot", CAMPUS_LLM_BACKEND="ollama")
    path = DATA.parents[1] / "logs/day20_5_probe.jsonl"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError("保留首次验收记录")
    service = load_service()
    try:
        snapshot = manifest(service.client)
        snapshot["baseline"] = "Day 20.5 local snapshot"
        lock = ROOT.parent / "day20_5_freeze.json"
        if not lock.exists():
            with lock.open("x", encoding="utf-8") as out:
                json.dump(snapshot, out, ensure_ascii=False, indent=2)
                out.write("\n")
        elif json.loads(lock.read_text()) != snapshot:
            raise ValueError("应用、题库或环境与专项冻结版本不符")
        evaluate(service, cases, by_id(read(DATA / "chunks.jsonl"), "chunk_id"), path)
    finally:
        service.close()


if __name__ == "__main__":
    main()
