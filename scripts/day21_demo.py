"""Show one live request and the ranks of its citations. No model or corpus imports."""
import argparse

import httpx


def explain(result):
    hits = result["hits"]
    yield f"动作 {result['action']}  检索后端 {result['backend']}"
    yield result["answer"]
    stages = result["stages"]
    yield " → ".join(f"{s['name']}({len(s['ids'])})" for s in stages)
    for ref in result["citations"]:
        n = ref["number"]
        key = ref["chunk_id"]
        if type(n) is not int or not 1 <= n <= len(hits) or hits[n - 1]["chunk_id"] != key:
            raise ValueError("引用编号与当前请求的候选块不一致")
        yield f"[{n}] {ref['title']}  {ref['url']}"
        ranks = []
        for stage in stages:
            ids = stage["ids"]
            rank = ids.index(key) + 1 if key in ids else "未入榜"
            ranks.append(f"{stage['name']}={rank}")
        yield f"    {key[:12]}  " + "  ".join(ranks)
    if not result["citations"]:
        yield "本次没有返回引用，请结合动作和原文判断。"


def run(client, question):
    health = client.get("/health").raise_for_status().json()
    print(f"API {health['status']}  busy={health['busy']}  健康检查未探测生成服务")
    response = client.post("/inspect", json={"question": question, "strategy": "hybrid"})
    if response.status_code == 503:
        detail = response.json().get("detail", "")
        hint = "等待已有请求完成" if "队列" in detail else "检查生成服务、容器和模型"
        raise SystemExit(f"HTTP 503 {detail}，请{hint}")
    for line in explain(response.raise_for_status().json()):
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口应在 1 至 65535 之间")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=70) as client:
            run(client, args.question)
    except httpx.HTTPError as exc:
        raise SystemExit(f"本地接口请求失败，请核对端口、问题和服务日志。{exc}") from exc


if __name__ == "__main__":
    main()
