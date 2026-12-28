"""Generation only. Retrieval and evidence checks stay local."""

import os
import re

import httpx

from app.llm import ollama


class VLLMClient(httpx.Client):
    """Connect only through a local SSH tunnel. Never follow redirects."""

    def __init__(self, port, model, key, *, transport=None):
        if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
            raise ValueError("CAMPUS_VLLM_PORT 需要有效的本地端口")
        if not model.strip() or not re.fullmatch(r"[!-~]+", key):
            raise ValueError("请配置 CAMPUS_VLLM_MODEL 和 CAMPUS_VLLM_API_KEY")
        self.model = model.strip()
        super().__init__(base_url=f"http://127.0.0.1:{int(port)}",
                         headers={"Authorization": f"Bearer {key}"},
                         trust_env=False, follow_redirects=False, timeout=45,
                         transport=transport)


def generation_client(backend=None):
    if backend is None:
        backend = os.getenv("CAMPUS_LLM_BACKEND", "ollama")
    if backend == "ollama":
        return httpx.Client(base_url=ollama.URL, timeout=45, trust_env=False)
    if backend == "vllm":
        return VLLMClient(os.getenv("CAMPUS_VLLM_PORT", "18001"),
                          os.getenv("CAMPUS_VLLM_MODEL", ""),
                          os.getenv("CAMPUS_VLLM_API_KEY", ""))
    raise ValueError("CAMPUS_LLM_BACKEND 仅支持 ollama 或 vllm")


def ask(client, question, *, system, output_format):
    if not isinstance(client, VLLMClient):
        return ollama.ask(client, question, system=system, output_format=output_format)
    if not question.strip() or not system.strip():
        raise ValueError("问题和提示词不能为空")
    response = client.post("/v1/chat/completions", json={
        "model": client.model, "stream": False,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": question}],
        "temperature": ollama.OPTIONS["temperature"], "seed": ollama.OPTIONS["seed"],
        "max_tokens": ollama.OPTIONS["num_predict"],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "evidence", "schema": output_format}},
    }).raise_for_status()
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        reason = choice["finish_reason"]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("无效的推理响应") from exc
    if reason == "length":
        raise ValueError("模型输出被截断")
    if reason != "stop" or not isinstance(content, str) or not content.strip():
        raise ValueError("未收到完整的模型回答")
    return {"message": {"content": content}, "done_reason": reason}
