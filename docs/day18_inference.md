# Day 18 推理服务切换与验收

## 本地已验证

在 WSL 项目根目录运行，使用原有 Ollama 与 Day 5 快照。

```bash
uv run --locked python -m scripts.day18_compare --target local-compat
```

同一条 2025 级转专业志愿题，固定证据 bd17d37a…，复用系统提示、JSON Schema、温度 0、种子 42 和输出上限 320。只比较生成与核证，跳过检索和精排。Ollama 0.11.10 容器的 /api/chat 与 /v1/chat/completions 均返回 200，qwen2.5:3b 两次均答「可以填报两个志愿 [1]」。不同接口的模板、默认参数和上下文设置可能不同。没有用冷启动和热启动耗时做速度对比。

首次直接读 chunks.jsonl，缺少 topic 等元数据，证据被过滤，两路均拒答且没有调用模型。改用 load_rows 合并文档与切块，并在回放前检查元数据。遇到相同拒答时先核对生成服务是否收到了请求。

## 2026-12-28 云端验收通过

恢复原数据盘后确认四个分片齐全。ModelScope 下载记录为 Qwen/Qwen2.5-7B-Instruct，未记录上游 revision。RTX 4090 D 24564 MiB，驱动 580.76.05，Python 3.12.3，vLLM 0.11.0、torch 2.8.0、transformers 4.57.6。启动日志确认 BF16 转 FP16，上下文 4096，启动参数 max-num-seqs 1、gpu-memory-utilization 0.90、enforce-eager。模型加载 14.2488 GiB，耗时 10.276 秒。请求后整卡已用 22061 MiB，含预分配缓存，非权重大小或峰值。

- 通过 SSH 转发 18001 到实例回环 8001。匿名 /v1/models 返回 401，鉴权返回 200 并列出 campus-qwen，云端 /v1/chat/completions 返回 200。
- 同题同证据「山财2025级转专业能填几个志愿？」第一次回放被误拒。7B 给出「两个」，引用 1 的原文逐字匹配，但旧数量校验需要回答含「志愿」。现在仅对数量问题额外接受完整匹配的短答，仍要求引文明确给出相同志愿数。错误数值、额外限定和只有名额的引文仍拒绝。
- 修复后 Ollama 3B 返回「可以填报两个志愿 [1]」，vLLM 7B 返回「两个 [1]」，均通过。FastAPI TestClient 调用 /ask 使用本地 snapshot、混合检索、云端生成与本地核证，HTTP 200，耗时 1974 ms，回答「两个 [1]」，命中教务处 bd17d37a… 原文。未测试公网 API。不同模型和引擎、单次测量，不能据此推断加速比。
- 本地记录在 logs/day18-vllm-20261228T133747395605Z.jsonl（首次失败）、logs/day18-vllm-20261228T133837092318Z.jsonl 和 logs/day18-ask-vllm-20261228T133850Z.json。验收后清空实例临时密钥，21:39 执行关机，SSH 与转发端口断开，开发者在控制台确认已关机。未进行 Day 19 云端压测。

## 首次关机时的历史记录

已通过 SSH 连接 RTX 4090 D，驱动 580.76.05，显存总量 24564 MiB，检查时空闲 24081 MiB，Python 3.12.3。独立目录位于云端数据盘 campus-day18。拟部署 Qwen2.5-7B-Instruct FP16，按[模型卡](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)的 76.1 亿参数估算，FP16 权重约 14.2 GiB，另需 KV 缓存与运行时空间。

已看到模型分片和依赖包下载，配置目标为 vLLM 0.11.0、PyTorch 2.8.0、Transformers 4.57.6。中断前尚未确认依赖安装和全部权重校验。配置文件里的版本、上下文上限 4096 和单序列限制均需以成功启动后的日志为准。关机后本地没有可核验的 vLLM 匿名请求、授权回放或云端 /ask 结果。SSH 可连接不等于推理验收通过。

本地 FastAPI 的 /ask 已有独立快照基线。志愿题返回 200，回答「可以填报二个志愿专业。 [1]」，引用 bd17d37a… 对应的教务处通知，原文支持数量。单次请求约 5.896 秒，不能据此声称云端加速。

### 恢复前先检查

实例已关机。若后续获准开机，先检查原数据盘的 model、venv、prepare.log、server.log 和 wheels.log，确认缺失项，再决定是否补下载。后台进程不会随关机自动续跑，不直接重用上次的进程编号。重新核对 SSH 地址与端口，使用新的临时密钥，禁止将密钥、登录信息或原始日志提交到仓库。若已有之前的完整联调记录，优先复核，避免重复计费。

下面是手动复现命令。先在云端核对实际 vLLM 版本、模型路径、模型版本和显卡。使用临时随机密钥，两端分别交互输入同一值。不要写入仓库或日志。服务只监听云主机回环地址。

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
vllm --version
read -rp '已下载的模型目录 ' MODEL_DIR
read -rsp '临时密钥 ' VLLM_API_KEY
export VLLM_API_KEY
: "${VLLM_API_KEY:?需要临时密钥}"
vllm serve "$MODEL_DIR" --served-model-name campus-qwen --host 127.0.0.1 \
  --port 8001 --dtype half --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.90 --enforce-eager
```

在 WSL 单独终端用平台提供的 SSH 连接信息建立隧道，首次连接前核对主机指纹。

```bash
read -rp 'SSH 用户名@主机 ' SSH_TARGET
read -rp 'SSH 端口 ' SSH_PORT
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18001:127.0.0.1:8001 -p "$SSH_PORT" "$SSH_TARGET"
```

在另一个 WSL 终端运行。先确认无密钥请求返回 401，再回放公开证据。使用 WSL 进程运行 API，Day 17 容器的回环地址无法直连 WSL 隧道。

```bash
curl -i http://127.0.0.1:18001/v1/models
```

确认隧道目标后执行以下命令。对照脚本会再次检查无密钥请求返回 401、带密钥请求成功且模型列表包含指定名称，任一检查失败即停止。

```bash
read -rsp '临时密钥 ' CAMPUS_VLLM_API_KEY
export CAMPUS_VLLM_API_KEY
export CAMPUS_VLLM_MODEL=campus-qwen
uv run --locked python -m scripts.day18_compare --target vllm
CAMPUS_LLM_BACKEND=vllm uv run --locked python -m uvicorn app.api:app --host 127.0.0.1 --port 18002
```

另开终端测试应用链路，只发送公开样例。启用云端后问题及检索片段会发往云主机。

```bash
curl -fsS http://127.0.0.1:18002/ask -H 'Content-Type: application/json' \
  -d '{"question":"山财2025级转专业能填几个志愿？"}'
```

记录 GPU、驱动、显存、模型版本、精度、上下文、vLLM 版本、两路原始结论与引用。核对数量为两个，引用能支持结论。不同模型和推理引擎同时变化，不能归因于引擎。脚本对固定题保守检查回答状态、引用编号、依据原文和回答中的数量。未覆盖的正确说法可能需要人工复核，不适用于通用语义评测。每路完成就写入 logs/day18-目标-时间.jsonl，失败时只保存异常类型。鉴权检查在 vLLM 请求前执行。停掉测试 API、隧道及云端服务，清理临时环境变量，确认实例停止计费。原应用默认仍使用 Ollama。

参考 [vLLM 结构化输出](https://docs.vllm.ai/en/stable/features/structured_outputs/)、[服务参数](https://docs.vllm.ai/en/stable/cli/serve/) 和 [环境变量](https://docs.vllm.ai/en/stable/configuration/env_vars/)。
