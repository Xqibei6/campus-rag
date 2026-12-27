"""Render API responses only. No model imports or inference in the UI process."""

from html import escape
from urllib.parse import urlsplit

import httpx


LABELS = {"dense": "纯向量", "hybrid": "混合检索 + 精排", "compare": "双策略对比"}
STAGES = {"dense": "向量检索", "bm25": "BM25", "rrf": "RRF 融合",
          "rerank": "精排", "scope": "学院偏好"}
ACTIONS = {"answer": "已回答", "partial": "部分有据", "clarify": "需要补充",
           "insufficient": "证据不足"}
ERRORS = {422: "请填写完整问题，最多 500 字、5 个子问题。", 502: "推理失败，请检查后端日志。",
          503: "推理服务繁忙或模型暂不可用，请稍后重试。", 504: "推理超时，请稍后重试。"}


def evidence(hit, cited):
    number = hit["number"]
    title = escape(hit["title"])
    url = hit["url"]
    if urlsplit(url).scheme in {"http", "https"}:
        title = f'<a target="_blank" rel="noopener noreferrer" href="{escape(url)}">{title} ↗</a>'
    section = " / ".join(hit["sections"])
    badge = '<b>已引用</b>' if cited else ""
    return f"""<details class="source" {'open' if cited else ''}>
      <summary>[{number}] {escape(section or hit["title"])} {badge}</summary>
      <div class="origin">{title}</div><div class="quote">{escape(hit["text"])}</div>
      <small>文本块 · {escape(hit["chunk_id"][:12])}</small></details>"""


def rankings(data, highlighted):
    # Include candidates lost before top 5. Rank by final position, then latest stage.
    stages = data["stages"]
    mappings = [{key: n for n, key in enumerate(s["ids"], 1)} for s in stages]
    final = {h["chunk_id"]: h["number"] for h in data["hits"]}
    order = dict.fromkeys(key for mapping in [final, *reversed(mappings)] for key in mapping)
    labels = "".join(f'<th>{STAGES[s["name"]]}</th>' for s in stages)
    rows = []
    for key in order:
        ranks = "".join(f'<td>{mapping.get(key, "–")}</td>' for mapping in mappings)
        css = ' class="highlight"' if key in highlighted else ""
        rows.append(f'<tr{css}><td>{escape(key[:10])}</td>{ranks}<td>{final.get(key, "–")}</td></tr>')
    return f"""<details class="ranking"><summary>候选排名 · {len(order)} 个文本块</summary>
    <div class="scroll"><table><thead><tr><th>文本块</th>{labels}<th>最终</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <small>数字表示名次，– 表示该阶段未入榜。最终名次对应原文编号。绿色标出任一策略引用的文本块。</small></details>"""


def card(data, highlighted):
    cited = {c["number"] for c in data["citations"]}
    hits = sorted(data["hits"], key=lambda h: h["number"] not in cited)
    refs = "".join(evidence(h, h["number"] in cited) for h in hits)
    steps = [(STAGES[s["name"]], s["ms"]) for s in data["stages"]]
    steps.append(("问答处理", data["qa_ms"]))
    timeline = "".join(
        f'<li><span>{label}</span><i><em style="width:{100 * ms / max(data["total_ms"], .001):.2f}%"></em></i>'
        f'<strong>{ms:.1f} ms</strong></li>' for label, ms in steps)
    backend = "Milvus" if data["backend"] == "milvus" else "本地快照"
    return f"""<article class="report">
      <div class="meta"><strong>{LABELS[data["strategy"]]}</strong>
      <span>{backend} · {data["total_ms"]:.0f} ms</span></div>
      <div class="reply {data["action"]}"><b>{ACTIONS[data["action"]]}</b>
      <div class="bodytext">{escape(data["answer"])}</div></div>
      <h3>处理耗时</h3><ol class="timeline">{timeline}</ol>{rankings(data, highlighted)}
      <h3>检索原文 · 已引用 {len(cited)} / {len(hits)}</h3>
      {refs or "未检索到原文"}</article>"""


def request_data(client, question, strategy):
    try:
        response = client.post("/inspect", json={"question": question, "strategy": strategy})
        if response.is_success:
            data = response.json()
            if data["strategy"] != strategy or data["backend"] not in ("milvus", "snapshot"):
                raise ValueError("服务返回的策略或后端不匹配")
            # Check the render contract before combining independent responses.
            card(data, set())
            return data
        message = ERRORS.get(response.status_code, "接口不可用，请检查 FastAPI 版本及服务状态。")
    except httpx.TimeoutException:
        message = "等待响应超时，请稍后重试。"
    except httpx.HTTPError:
        message = "无法连接 FastAPI，请检查后端服务。"
    except (AttributeError, KeyError, TypeError, ValueError):
        message = "接口返回格式异常，请检查服务版本。"
    return f'<article class="report">{LABELS[strategy]} · {message}</article>'


def compare(question, mode, client):
    if not question.strip() or len(question.strip()) > 500:
        yield '<div class="note">请输入 1 到 500 字的问题。</div>'
        return
    modes = ("dense", "hybrid") if mode == "compare" else (mode,)
    prefix = f'<div class="asked">{escape(question.strip())}</div><div class="reports">'
    results = []
    cards = ""
    for strategy in modes:
        yield prefix + cards + f'<article class="report running">{LABELS[strategy]} · 正在查询…</article></div>'
        results.append(request_data(client, question.strip(), strategy))
        highlighted = {ref["chunk_id"] for result in results if isinstance(result, dict)
                       for ref in result["citations"]}
        cards = "".join(card(r, highlighted) if isinstance(r, dict) else r for r in results)
    yield prefix + cards + "</div>"
