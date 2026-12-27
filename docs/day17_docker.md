# Day 17 · 本机独立容器部署

目标环境为 Docker Desktop 的 WSL2 Ubuntu、Linux x86_64、Python 3.11、Docker Compose 2.24.4 及以上（覆盖文件使用 `!override`）。从项目根目录运行。此配置仅供本机使用，未配置公网认证。

## 请求如何流动

```text
浏览器 127.0.0.1:17860 → ui:7860 → api:8000 → milvus:19530
                                    └→ host.docker.internal:11434 → 宿主机已发布的 Ollama
本机接口检查 127.0.0.1:18000 ────────────┘
```

浏览器只访问 Gradio。Gradio 的 Python 进程通过 Compose 服务名 api 请求 /ask。API 通过服务名 milvus 检索，使用本地只读快照做 BM25 和精排。容器内的 127.0.0.1 只能访问该容器自己的服务，因此各自的健康检查使用回环地址，跨服务调用使用服务名。

在这台 Docker Desktop 主机上，原项目的 Ollama 容器已经把 11434 发布到宿主机回环地址。API 通过 Docker Desktop 提供的 host.docker.internal 访问它。两套服务共享一次模型部署，不需要两个 Ollama 同时占用显存。纯 Linux 主机需要单独配置从容器可达的推理地址，不能假定该域名或回环转发可用。

## 准备

- 需要 [Day 5 本地快照](day5_vectors.md)、[Day 15 模型和问答配置](day15_api.md)。仓库不含原始数据、向量或模型权重。保留 data/processed 下的 documents.jsonl、chunks.jsonl、day5_dense/ 和 models 下两个 BGE 模型目录。
- 先核对本机 Ollama 已有 qwen2.5:3b。使用原项目的方式启动时运行下列命令。已有外部 Ollama 时跳过启动，通过 CAMPUS_OLLAMA_URL 指定可信地址，避免端口冲突。
- 镜像在 CPU 上运行两个 BGE 模型。只有生成调用共享的 Ollama。使用单个 API worker，避免重复加载。原项目的端口和数据卷保持不变。

```bash
docker compose --profile generation up -d --wait ollama
docker compose --profile generation exec -T ollama ollama list
export CAMPUS_UID="$(id -u)" CAMPUS_GID="$(id -g)"
dc17() { docker compose -p campus-rag-check -f compose.yaml -f compose.app.yaml "$@"; }
dc17 config --services
```

下文命令在定义了 dc17 的同一 WSL 终端中执行。不要为独立栈开启 generation profile。原项目名为 campus-rag，测试项目名为 campus-rag-check。

## 构建和启动

两种构建方式任选其一。都使用同一份 [依赖脚本](../deploy/cpu_requirements.py)，从 uv.lock 导出带哈希的非开发依赖，排除 CUDA 组件并固定官方 torch 2.8.0+cpu 安装包。宿主机的 .venv 和 GPU 设置不变。

**WSL 缓存构建（本次验证）** 使用本机 uv 缓存，从干净的临时目录向 BuildKit 提供依赖。完成后自动回收临时目录。需要 Python 3.11 和与镜像兼容的 Linux amd64 环境。

```bash
uv run --locked python deploy/cpu_requirements.py --cached-build
```

如已有官方 CPU wheel，可追加 `--wheels <本地目录>`。目录中应有 `torch-2.8.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl`。本次在项目内用 `--wheels logs/day17-build/parallel` 通过了校验。文件只留在本机。其他平台或版本需同步核对 ABI 和哈希。

**在线构建** 可执行 `dc17 build api`。依赖由 Docker 构建阶段在线获取。此次网络下载较慢，在下载 uv 时停止了这条路径，未验证完整在线构建。

首次建库时手动运行 seed。它会写入当前项目的独立数据库，校验完整快照后发布 campus_chunks 别名。日常启动不自动写入。若已有数据，只在明确需要更新时运行 seed。

```bash
dc17 up -d --wait milvus
dc17 run --rm --no-deps seed
dc17 up -d --no-build --wait --wait-timeout 280 milvus api ui
dc17 ps
```

打开 [学生问答页](http://127.0.0.1:17860) 或 [API 文档](http://127.0.0.1:18000/docs)。API 启动时比对 Milvus 与本地快照，缺库或不匹配时停止。/health 可用仅表示 API 已启动，仍需用生成题检查 Ollama。

## 验证持久化

确认操作目标为独立栈。记录容器 ID 和命名卷创建时间，再重新创建三个容器。整个过程不运行 seed。

```bash
dc17 ps -q
docker volume inspect -f '{{.CreatedAt}}' campus-rag-check_milvus-data
dc17 up -d --force-recreate --no-build --wait --wait-timeout 280 milvus api ui
dc17 ps -q
docker volume inspect -f '{{.CreatedAt}}' campus-rag-check_milvus-data
dc17 exec -T api python - <<'PY'
from app.ingestion.import_snapshot import LIVE, URI, MilvusClient, load_rows, matches, row_count
client = MilvusClient(uri=URI, timeout=8)
try:
    rows = load_rows()
    print(URI, row_count(client, LIVE), matches(client, LIVE, rows))
finally:
    client.close()
PY
curl --noproxy '*' -fsS http://127.0.0.1:18000/health
curl --noproxy '*' -fsS http://127.0.0.1:18000/ask -H 'Content-Type: application/json' -d '{"question":"山财2025级转专业能填几个志愿？"}'
```

本机实测使用 Docker 27.2.0 和 Compose 2.29.2。最终镜像约 1.42 GB，默认运行用户 1000:1000。未挂载时镜像中的 /srv 不含数据、模型、开发环境和个人文件。

| 核验项 | 实测结果 |
|---|---|
| 首次导入 | previous 为空，written=993，total=993 |
| 重建 | Milvus 容器 99daecce8736 → ed9fa6017084，API 和 UI 的 ID 也均改变 |
| 独立卷 | 两次创建时间均为 2026-12-27T13:36:00Z |
| 重建后 | 三个容器均 healthy。别名指向 campus_chunks_v1。993 条记录与快照逐条一致 |
| 问答 | 重建前 T10 按年级追问，志愿题回答两个。重建后从 Windows 浏览器打开学生页，志愿题仍答两个，能展开第 1 条原文并查看教务处链接。Ollama 的 /api/chat 返回 200 |
| 原环境 | 原学生页 7860 与测试页 17860 均返回 HTTP 200。原项目未换卷 |

原服务和独立栈的检索设备不同。此次验证不用于估计并发能力或对比推理速度。

## 日常维护

- 日常启动使用 `dc17 up -d --no-build --wait --wait-timeout 280 milvus api ui`。检查错误使用 `dc17 logs --tail 60 api ui milvus`。停止独立栈使用 `dc17 stop ui api milvus`。保留命名卷，避免带 -v 删除数据。命名卷仍需另做备份。
- 模型和快照通过只读挂载提供。若文件权限为 600，设置与 WSL 文件所有者一致的 UID、GID。端口和推理地址可参考 [.env.example](../.env.example)。不要提交 .env、模型、数据卷或本地 wheel。
- [部署测试](../tests/test_day17.py)检查锁文件导出、CPU 包校验、网络隔离、只读挂载和启动顺序。未安装 Compose 时会跳过配置测试。真实浏览器和数据库重建验证单独执行。
