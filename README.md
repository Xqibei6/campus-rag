# CampusRAG · 校园政策问答

学生问「我想转入山财计科，纸质申请表哪天之前交？」时，系统需要先弄清学生适用哪一届政策。CampusRAG 从山东财经大学公开文件中查找条款，给出带出处的回答。多个版本都有充分证据时，分别列出规定再追问。缺少依据时，指出哪些部分无法确认。

[本地部署与现场演示](docs/day21_demo.md) · [架构与排错](docs/day21_architecture.md) · [评测结果](#如何看评测结果) · [学生界面](docs/day16_ui.md)

## 一次真实问答

下面是本地快照中两份通知的结果。日期仅对应当时收录的文件，办理前请核对学校最新通知。

> 目前查到的转入纸质申请表提交期限如下。<br>
> 2025级：8月24日 16:00 前 [1]<br>
> 2023级：8月27日 16:00 前 [2]<br>
> 其他年级请勿直接套用以上时间。<br>
> 请问你是哪一级入学的学生？

此时 API 返回 `clarify`，学生可展开两处引用查看原文并打开学校网页。单轮服务不保存对话历史，补充年级时请重新提交完整问题。

## 系统如何工作

```mermaid
flowchart TD
    A["公开网页与附件"] --> B["解析章节、来源和原文位置"]
    B --> C["分块与本地快照"]
    C --> D["BGE-M3 向量 · NumPy 或 Milvus"]
    C --> E["BM25 词项索引"]
    Q["学生 → Gradio → FastAPI"] --> R["范围识别与双路检索"]
    R --> D
    R --> E
    D --> F["按块做 RRF 融合"]
    E --> F
    F --> G["前 12 条精排 · 最多保留 5 条"]
    G --> H{"版本和办理条件是否明确"}
    H -->|需要补充| I["分情况列出依据或直接追问"]
    H -->|明确| J["按子问题抽取或生成草稿"]
    J --> K["核对原文、适用范围与子问条件"]
    K --> L["完整回答、部分回答或拒答"]
    I --> M["展示答案、引文和来源链接"]
    L --> M
```

默认服务在本地运行。编码用 CPU，交叉编码器优先使用 CUDA，Ollama 提供 Qwen2.5 3B。可切换到已发布的 Milvus 集合或通过 SSH 隧道连接 vLLM。服务端保留请求上限和队列，学生端不需要选择检索参数。

## 从仓库开始

在 WSL2 Ubuntu 项目根目录使用 Python 3.11 和 uv。下列测试不需要下载学校原件或模型。

```bash
uv sync --locked --python 3.11
uv run --locked pytest -q
```

只想运行测试时，可使用[独立 CPU 环境](docs/day21_demo.md#仅运行测试的-cpu-环境)，省去 CUDA 依赖。

仓库不分发原始文件、模型权重、向量快照或 Docker 卷。首次运行请按[部署清单](docs/day21_demo.md)准备数据。已有快照、两套 BGE 权重和 Ollama 模型时，启动本地服务。

```bash
docker compose --profile generation up -d --wait ollama
CAMPUS_DENSE_BACKEND=snapshot CAMPUS_LLM_BACKEND=ollama uv run --locked uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

另开终端运行 `uv run --locked python -m ui.main`，访问[学生问答页](http://127.0.0.1:7860)。也可直接调用 [FastAPI](docs/day15_api.md)。

```bash
curl -fsS http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"山财2025级转专业能填几个志愿？"}'
```

想看一条引用在各阶段排第几，可在 API 启动后运行下列命令。它只发送一次问答请求，在同一次响应中核对引用编号和块 ID。

```bash
uv run --locked python -m scripts.day21_demo '山财第十七届全国大学生数学竞赛，只在省科协网站报了名就有参赛资格吗？'
```

## 如何看评测结果

| 观察对象 | 实测结果 | 解释范围 |
|---|---|---|
| [精排深度](evaluation/reports/day11_rerank.md) | 同轮补测中，候选从 20 减至 12，检索 P95 从 699 降至 437 ms | 32 道可答开发题两档都在前五找全证据。候选深度基于开发集选择，不包含生成耗时 |
| [首次冻结验收](evaluation/reports/day20_final.md) | 10 道保留题前五找全 10 道，严格整题通过 1 道 | 全为可答题。真实引文仍可能对应错误结论 |
| [补充来源首次验收](evaluation/reports/day20_5_round2.md) | 6 道可答、2 道澄清、2 道拒答，严格通过 6/10 | 来源和题型变化，不能直接与上一行计算涨幅 |
| [修复后回归](evaluation/reports/day20_5_versions.md) | 开发集动作匹配 72/90，完整回答且引用覆盖 59/78 | 两批历史题都已用于排错，当前没有未见题的严格得分 |
| [云端生成压测](docs/day19_e4.md) | RTX 4090 D 上共 944 次正式生成。固定输入 256、输出 32 tokens，并发 1 到 32 时总输出从 43.74 增至 546.02 tokens/s | 首个非空片段 P95 同时从 239.2 增至 1417.4 ms。直连生成服务，与完整问答性能分开报告 |

## 代码与实验导航

- **入库**　[采集](docs/data_collection.md)、[解析](docs/document_parsing.md)、[切块](docs/chunking.md)、[向量快照](docs/day5_vectors.md)、[Milvus 发布与一致性](docs/milvus.md)。
- **检索**　[纯向量基线](docs/day8_retrieval.md)、[BM25](evaluation/reports/day9_bm25.md)、[RRF](evaluation/reports/day10_hybrid.md)、[范围筛选](evaluation/reports/day12_filters.md)、[切块对照](evaluation/reports/day12_chunks.md)。
- **问答**　[服务调度](app/service.py)、[版本判断](app/chains/versions.py)、[证据决策](app/chains/evidence.py)、[原文恢复](app/chains/grounding.py)、[子问共享](app/chains/reuse.py)、[生成消融](evaluation/reports/day13_e3.md)。
- **运行**　[Docker 独立部署](docs/day17_docker.md)、[本地与云端推理](docs/day18_inference.md)、[早期提示词基线](docs/day7_prompt.md)。

本项目面向本机演示，未提供公网身份认证。政策范围识别依赖标题、元数据和规则，引用核验不能证明所有自然语言推断成立。不要提交姓名、学号或其他个人资料。
