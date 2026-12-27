"""One local, stateless Ollama chat call shared by both Day 7 runs."""

import os

import httpx

MODEL = "qwen2.5:3b"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 320}
URL = os.getenv("CAMPUS_OLLAMA_URL", "http://127.0.0.1:11434")


def model_info(client: httpx.Client) -> dict:
    tags = client.get("/api/tags").raise_for_status().json()["models"]
    model = next((t for t in tags if t["name"] == MODEL), None)
    if not model:
        raise RuntimeError(f"本地 Ollama 缺少 {MODEL}")
    version = client.get("/api/version").raise_for_status().json()["version"]
    return {"model": model, "ollama": version, "options": OPTIONS}


def ask(client: httpx.Client, question: str, *, system: str | None = None,
        output_format: dict | None = None) -> dict:
    """Start a fresh chat every time. No labels or previous turns."""
    if not question.strip():
        raise ValueError("问题为空")
    messages = [{"role": "user", "content": question}]
    if system is not None:
        if not system.strip():
            raise ValueError("提示词为空")
        messages.insert(0, {"role": "system", "content": system})
    payload = {
        "model": MODEL, "stream": False, "options": OPTIONS, "messages": messages,
    }
    if output_format is not None:
        payload["format"] = output_format
    response = client.post("/api/chat", json=payload)
    response.raise_for_status()
    data = response.json()
    if not data.get("done") or not data.get("message", {}).get("content", "").strip():
        raise ValueError("未收到有效的模型回答")
    return data
