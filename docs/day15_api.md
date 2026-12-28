# Day 15 · 本地 FastAPI 服务

## 启动

在 WSL 项目根目录运行。需要 [Day 5 向量快照](day5_vectors.md)、与快照匹配的原文和分块、BGE-M3 和 [精排模型](../evaluation/reports/day11_rerank.md) 缓存。生成分支还需要 [本地 Ollama 和 qwen2.5:3b](day7_prompt.md)。仅在本机演示，未配置身份认证。

```bash
uv sync --locked
docker compose --profile generation up -d --wait milvus ollama
CAMPUS_DENSE_BACKEND=milvus uv run --locked uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Milvus 模式要求 [已发布的向量集合](milvus.md) 与本地快照一致。服务启动时逐行校验，失败时终止启动。更换集合后重启 API，运行期间勿切换别名。省略环境变量时默认使用 snapshot，仅用本地检索和规则追问可跳过 Docker 启动。浏览器访问 [交互文档](http://127.0.0.1:8000/docs)。另开一个终端执行下列请求。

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
| 503 | API 执行位与等待位均已占满，或无法连接生成服务 |
| 504 | API 排队和处理累计超过 60 秒，或上游超时。HTTP 客户端各阶段超时设置为 45 秒 |

## 实现和局限

- [服务层](../app/service.py)沿用 Day 14 快照路径。加载时校验原文和切块哈希、向量与块 ID 对齐。BGE-M3 使用 CPU，精排优先使用 CUDA。向量检索（Milvus 或 NumPy）和 BM25 各取 20 条，RRF 融合后精排前 12 条。Milvus 模式使用 campus_chunks 别名做向量检索，BM25 与精排使用匹配的本地快照。Milvus 出错不会自动回退。
- 转专业关键词触发前筛和学院偏好，复用 Day 13 交表追问和逐项核证。其他主题允许使用非转专业证据，按已知年级检查引用。关键词可能漏掉隐含意图，也可能误判其他业务中的“转入”。未验证通用回答准确率。
- [HTTP 层](../app/api.py)通过 lifespan 在每个进程启动时加载一次检索模型和索引，关闭时等待推理结束并关闭客户端。Ollama 自行管理生成模型。每加一个 worker 都会额外加载一套检索模型。
- Day 18 更新。单个 Uvicorn 进程内，/retrieve、/ask、/inspect 共用 2 个执行线程和 2 个等待位。前端可同时转发 5 个请求，另有 Gradio 自身的 2 个等待位。API 超时从进入 infer 开始计算，不含前端等待。未获执行位就超时的请求退出队列，已派发的同步计算实际结束后才释放执行位。健康检查不占名额。底层永久卡住仍需运维干预。
- Embedding、精排、生成各有独立互斥锁，同一阶段一次处理 1 个请求，不同阶段可以重叠。锁不能保证整卡显存绝对安全。超时后不再进入新的受限阶段，已进入的生成阶段可能继续完成多个子问题。关闭服务时先等已派发任务结束。
- [接口测试](../tests/test_api.py)使用小型检索数据和模拟上游，运行 `uv run --locked pytest -q tests/test_api.py`。

## Day 15 补充联调

首次联调因 Docker Desktop 引擎故障，两次生成请求均收到 503。恢复原有容器后，Milvus 别名 campus_chunks 指向 campus_chunks_v1，993 条记录与本地快照逐条一致。以 Milvus 模式启动 Uvicorn，Ollama 0.11.10 加载 qwen2.5:3b。上述四条请求均返回 200，T10 按年级给出两条引用并追问，志愿题回答两个专业志愿并引用第 1 条。

补测「山财2026年手机预报到时申请绿色通道，填写信息后还要传材料吗？」时，模型草稿曾将移动端说明误标为第 2 或第 4 条，审核返回 insufficient。现在非转专业问题会排除明确冲突的平台章节，送入生成模型时保留检索编号。若草稿引文不匹配，仅在同文档、同章节且位置重叠的合格候选中尝试恢复。要求引文与问题至少共享连续四个字符，统一中文单双引号后只有一个候选块完整包含引文，再取原文重新核证。复测返回第 5 条移动端操作说明，要求上传附件。该规则只能校对摘录位置，不能证明一般语义蕴含。平台识别依赖关键词，未覆盖所有歧义。

可用 `uv run --locked pytest -q tests/test_api.py tests/test_live_backend.py` 复测接口与后端选择。自动化测试使用替身，真实联调需同时检查进程日志中的 Milvus 搜索和容器中的 Ollama 请求。
