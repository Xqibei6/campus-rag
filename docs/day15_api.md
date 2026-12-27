# Day 15 · 本地 FastAPI 服务

## 启动

在 WSL 项目根目录运行。需要 [Day 5 向量快照](day5_vectors.md)、与快照匹配的原文和分块、BGE-M3 和 [精排模型](../evaluation/reports/day11_rerank.md) 缓存。生成分支还需要 [本地 Ollama 和 qwen2.5:3b](day7_prompt.md)。仅在本机演示，未配置身份认证。

```bash
uv sync --locked
docker compose --profile generation up -d ollama
uv run --locked uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

仅检索和规则追问可以跳过第二条。浏览器访问 [交互文档](http://127.0.0.1:8000/docs)。另开一个终端执行下列请求。

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' -d '{"question":"山财2026级手机迎新绿色通道上传材料"}'
curl -sS http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question":"我想转入山财计科，纸质申请表哪天之前交？"}'
curl -sS http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question":"山财2025级转专业能填几个志愿？"}'
```

## 接口约定

| 请求 | 返回 |
|---|---|
| GET /health | status 为 ok 表示 API 已启动，busy 表示当前有推理任务。不会主动探测 Ollama |
| POST /retrieve | hits 按精排顺序返回，最多 5 条。无候选时返回空数组 |
| POST /ask | action 取 answer、partial、clarify 或 insufficient，另含 answer、citations、missing。无候选且无规则追问时返回 insufficient |

两个 POST 接口只接收 question。去除首尾空白后长度为 1 至 500 个字符，按中英文问号拆分，至多 5 个子问题。单轮请求没有会话记忆，补充年级时需重发完整问题。

hits 和 citations 共用字段 number、chunk_id、title、url、sections、text。编号从 1 起，对应本次检索顺序。若回答仅引用第 2 条，citations 只返回一项且保留 number=2。引用不保证通用语义正确，仍需核对条款和适用条件。

| HTTP 状态 | 处理 |
|---|---|
| 200 | 请求处理完成。是否有充分证据单独看 action |
| 422 | 请求字段、长度或子问题数量不合法 |
| 502 | 推理异常、引用越界或生成响应无效 |
| 503 | 另一个请求仍在推理，或无法连接本地 Ollama |
| 504 | API 等待推理超过 60 秒，或上游超时。HTTP 客户端各阶段超时设置为 45 秒 |

## 实现和局限

- [服务层](../app/service.py)沿用 Day 14 快照路径。加载时校验原文和切块哈希、向量与块 ID 对齐。BGE-M3 使用 CPU，精排优先使用 CUDA。NumPy 全库内积和 BM25 各取 20 条，RRF 融合后精排前 12 条。此版本没有连接 Milvus，更新快照需要重启进程。
- 转专业关键词触发前筛和学院偏好，复用 Day 13 交表追问和逐项核证。其他主题允许使用非转专业证据，按已知年级检查引用。关键词可能漏掉隐含意图，也可能误判其他业务中的“转入”。未验证通用回答准确率。
- [HTTP 层](../app/api.py)通过 lifespan 在每个进程启动时加载一次检索模型和索引，关闭时等待推理结束并关闭客户端。Ollama 自行管理生成模型。每加一个 worker 都会额外加载一套检索模型。
- 事件循环处理 HTTP，独立单线程负责同步模型推理。超时只结束 HTTP 等待，计算可能继续，期间新推理返回 503，健康检查可用。任务结束后恢复接单。若底层永久卡住，需要运维干预。
- [接口测试](../tests/test_api.py)使用小型检索数据和模拟上游，运行 `uv run --locked pytest -q tests/test_api.py`。本次真实 Uvicorn 本机验证中，健康检查与迎新检索成功，T10 返回两个年级的时限、引用和追问。依赖生成的两次请求返回 503，Docker 引擎启动失败，真实生成仍待联调。
