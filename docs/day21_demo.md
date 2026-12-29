# 复现 CampusRAG 与现场演示

## 选择起点

| 当前已有的资源 | 从哪里开始 |
|---|---|
| 只有 Git 仓库 | 先运行第 1 步。代码测试可独立完成，问答需继续准备数据与模型 |
| 模型和快照都在 | 从第 3 步启动，不覆盖历史向量 |
| 要验证 Milvus | 先完成第 2 步，然后按文末的集合发布说明操作 |

### 1. 环境与代码检查

在 WSL2 Ubuntu、Python 3.11、uv 环境运行。下列命令从项目根目录执行。首次安装需要访问 Python 包源，PyTorch 和 CUDA 依赖需要数 GB。本机实测使用 RTX 4060 Laptop。Compose 的 Ollama 服务请求 NVIDIA GPU，需要 Docker Desktop 支持 WSL 和 GPU。

```bash
uv sync --locked --python 3.11
uv run --locked pytest -q
```

代码测试使用替身和入库的小型样例，不需要本地大学原件、Milvus 或大模型。真实题库和文档位置的一致性检查单独执行。

### 2. 首次构建快照

[公开来源清单](../data/sources.jsonl)保留原始网址。学校页面会更新，外网也可能无法访问。依次执行，遇到失败按[采集](data_collection.md)和[解析](document_parsing.md)记录检查缺失来源。下面的解析、切块与编码会更新本地结果，已有实验快照应另存。

```bash
uv run --locked python -m app.ingestion.collect
uv run --locked python -m app.ingestion.parse
uv run --locked python -m app.ingestion.chunk
uv run --locked hf download BAAI/bge-m3 \
  pytorch_model.bin tokenizer.json tokenizer_config.json special_tokens_map.json \
  config.json sentencepiece.bpe.model \
  --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3
uv run --locked hf download BAAI/bge-reranker-v2-m3 \
  model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json \
  config.json sentencepiece.bpe.model \
  --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3
uv run --locked python -m scripts.day5_dense
```

检查 `data/processed/` 内的 documents.jsonl、chunks.jsonl 和 day5_dense 目录。参考快照包含 21 份文件、993 个块，向量维度 1024。新采集数据的数量可能不同。

要比较历史标注，先执行 `uv run --locked python -m scripts.day20_eval audit`。它检查原 90 道开发题和 10 道历史题的来源、分组、坐标与原文摘要。如果原文更新导致校验失败，应重新核对标注与版本。不能通过改写冻结清单让新数据沿用历史分数。仅演示新快照不必运行历史评分。

### 3. 启动本地服务

终端 A 启动 Ollama 并确认模型。若已在本机运行 Ollama，可跳过 Compose，默认地址为 127.0.0.1 的 11434 端口。

```bash
docker compose --profile generation up -d --wait ollama
docker compose exec -T ollama ollama list
```

首次缺少模型再执行 `docker compose exec -T ollama ollama pull qwen2.5:3b`。然后在同一终端启动 API。保留单个 worker，避免冗余加载模型。

```bash
CAMPUS_DENSE_BACKEND=snapshot CAMPUS_LLM_BACKEND=ollama \
  uv run --locked uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

终端 B 运行 `uv run --locked python -m ui.main`，打开 [Gradio 问答页](http://127.0.0.1:7860)。也可先访问 [API 文档](http://127.0.0.1:8000/docs)。演示结束在各自终端按 Ctrl+C。只有本次独占 Ollama 时才考虑停止容器。

## 三分钟演示

**第一分钟，展示为什么需要澄清。** 输入「我想转入山财计科，纸质申请表哪天之前交？」。在参考快照中，应分别看到 2025 级和 2023 级的日期、引用与年级追问。打开两份原文，核对申请表、转入方向和截止时间。补充条件时重新发送完整问题。

**第二分钟，展示如何核对来源。** 输入「山财第十七届全国大学生数学竞赛，只在省科协网站报了名就有参赛资格吗？」。核对回答提到了两个渠道、信息一致，并打开通知确认是第十七届全国赛。同一标题可能同时带有另一个层级的届次。引用编号由当前排序决定。

在另一个终端运行[排名跟踪脚本](../scripts/day21_demo.py)。默认连接 8000，独立容器栈可追加 `--port 18000`。

```bash
uv run --locked python -m scripts.day21_demo '山财第十七届全国大学生数学竞赛，只在省科协网站报了名就有参赛资格吗？'
```

本地快照实测中，引用块 `f416ec2b84b7` 的排名依次为向量 2、BM25 3、RRF 3、精排 2。两路各取 20 条后，去重得到 28 条，精排读取前 12 条。脚本打印同一次请求的排名，未入榜不等于全文没有相关资料。

**第三分钟，展示排错。** 以下请求不需要人为停服。检查健康状态、检索输出和生成响应，分别判断哪一步出了问题。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' \
  -d '{"question":"山财2025级转专业能填几个志愿？"}'
curl -sS -i http://127.0.0.1:8000/inspect -H 'Content-Type: application/json' \
  -d '{"question":"山财2025级转专业能填几个志愿？","strategy":"hybrid"}'
```

| 观察 | 下一步 |
|---|---|
| 健康检查通过、检索有结果、生成返回 503 | 先看 detail。生成服务不可用时检查容器和模型。等待队列已满时检查并发与等待时间 |
| 200 但回答不完整 | 检查 action 和引用。比较 hits 中是否包含原文，检查是否有子问缺证 |
| 正确块未入前五 | 用 stages 比较 dense、bm25、rrf、rerank 与可选 scope 的块 ID，定位首次丢失处 |
| 引用内容相同但年份不对 | 标记来源错误。核对标题、届次、方向和年级，不能按关键词命中判对 |

Day 21 实测时，Docker Desktop 因无法访问残留的临时套接字而启动失败。Uvicorn 的健康检查和规则追问都返回 200，两道生成请求均返回 503。确认引擎已停止、临时目录中仅有该失效文件后备份原目录，恢复 Docker 和 Ollama，使用原问题再测，三个问题均返回 200，志愿题回答两个。这里使用本地快照，未重建 Milvus。故障排查先读错误日志，避免把清空数据卷当作通用修复。

## 按需启用 Milvus

按[集合发布指南](milvus.md)核对端口、别名和已有数据。仅在首次准备或明确要发布当前快照时执行导入。已发布同一快照时跳过导入。

```bash
docker compose up -d --wait --wait-timeout 110 milvus
uv run --locked python -m app.retrieval.milvus_store
uv run --locked python -m app.ingestion.import_snapshot
uv run --locked python -m scripts.day6_check
```

把 API 启动命令中的 `CAMPUS_DENSE_BACKEND` 改为 `milvus` 并重新启动。服务启动时校验集合与本地快照。保持同一版本，运行时不要切换别名。完整的独立容器栈另见[部署指南](day17_docker.md)。

## 仅运行测试的 CPU 环境

Linux x86_64、Python 3.11 上也可沿用[容器 CPU 依赖](../deploy/cpu_requirements.py)，避免下载整套 CUDA 包。在项目根目录执行。下面在临时目录中建独立环境，使用锁定的 CPU wheel 摘要，不改变项目 .venv。已有对应本地 wheel 时可将代码里的 None 换成存放该 wheel 的目录 Path 对象。

```bash
cpu_env=$(mktemp -d)
uv venv --python 3.11 "$cpu_env"
"$cpu_env/bin/python" - <<'PY'
from pathlib import Path
import sysconfig
from deploy.cpu_requirements import install

install(Path(sysconfig.get_path("purelib")), None)
PY
uv export --locked --only-dev --no-header --no-annotate | \
  uv pip install --python "$cpu_env/bin/python" --require-hashes --no-deps -r -
"$cpu_env/bin/python" -m pytest -q
```

## Day 21 验收记录

- 工作区与仅含 Git 文件的全新 CPU 虚拟环境各通过 514 项测试。新环境使用本地缓存的 CPU wheel 和 uv 缓存。全新 GPU 环境安装大型依赖时下载反复重试，本轮停止下载。GPU 路径使用已安装的开发环境验证。
- 在隔离目录使用缓存的公开原件重新解析和分块，documents.jsonl 和 chunks.jsonl 与参考快照逐字节一致。未重新下载校方文件、编码向量或发布新集合。
- 快照与已有 Milvus 集合各经 Uvicorn 和本地 Ollama 实测同三问。转入交表返回带两条引用的澄清，第十七届竞赛报名要求引用对应通知，志愿数回答两个。两种后端各三次 HTTP 200。
- Gradio 首页返回 200，直接调用学生端回调，经实际 /ask 得到含正确届次和双渠道要求的 HTML。未模拟浏览器点击。临时服务与本轮启动的容器已停止，数据卷保留。
