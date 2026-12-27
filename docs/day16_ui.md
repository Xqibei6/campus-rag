# Day 16 · 在 Gradio 对比检索策略

按 [Day 15 服务指南](day15_api.md)准备快照、模型和本机服务。WSL 项目根目录执行下列命令，两个 Python 进程分别占用一个终端。

```bash
uv sync --locked
docker compose --profile generation up -d --wait milvus ollama
CAMPUS_DENSE_BACKEND=milvus uv run --locked uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
uv run --locked python -m ui.main
```

打开 [本地问答页](http://127.0.0.1:7860)。服务只监听本机，不生成公网分享链接。Gradio 只调用 FastAPI，不另行加载检索或生成模型。当前为单轮问答。用户补充年级时要重发完整问题。

## 从页面追到原文

1. 点击「新生 · 迎新」示例，选「双策略对比」，点击「查询政策」。
2. 展开两侧「候选排名」。绿色标出本次任一侧引用的块。名次从 1 开始，短横线表示没有进入对应列表。使用完整块 ID 关联各阶段，表中只显示前 10 位。
3. 展开原文，核对最终名次、章节和引用内容。标题链接可查看校方文件。原文区展示检索前五，后续核证可能排除其中不适用的证据。

## 对照口径

`POST /inspect` 接受 `{"question":"山财2025级转专业能填几个志愿？","strategy":"hybrid"}`。默认 hybrid。原有 /ask 和 /retrieve 响应保持不变。一次调用只检索一次，回答与排名使用同一批候选。响应增加 strategy、backend、hits、stages、qa_ms、total_ms。每个阶段按执行顺序返回名称、毫秒耗时和有序块 ID。

| 模式 | 候选处理 |
|---|---|
| dense | 向量检索前 20，取前 5 |
| hybrid | 向量和 BM25 各取 20，RRF 合并，精排前 12，取前 5。转专业场景在最终选取时加学院偏好 |
| 双策略对比 | 界面先请求 dense，再请求 hybrid。单侧失败时保留另一侧的结果 |

两侧共享转专业条件前筛、生成和引用校验。向量阶段包含范围提取和问题编码。问答处理包含规则分支，按需调用 Ollama 并核证。总耗时从开始检索到问答链返回，不含浏览器排队、网络、渲染和模型启动。各阶段计时独立，可能存在微小计时开销。本页用于逐例排查，冷启动、生成长度和执行顺序都会影响总耗时。

## 本机验证

N11 手机端绿色通道问题经浏览器、Gradio、FastAPI、Milvus、Ollama 实测。移动端操作原文所在块以 `4f4da74560` 开头。纯向量排第 12，未进前五，结果为证据不足。混合策略中该块向量排第 12，BM25 第 4，RRF 第 6，精排第 5，回答引用第 5 条，支持上传相关附件。一次对比中精排耗时 360.9 ms。仅为一次观测，无法据此推断平均收益或单个模块的独立贡献。

```bash
uv run --locked pytest -q tests/test_day16.py tests/test_api.py tests/test_live_backend.py
uv run --locked pytest -q
```
