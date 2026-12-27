# Day 16 · 学生校园政策问答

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

## 查询政策

输入完整问题或点击示例填入问题，按需补充年级、学院、办理事项后点击「查询政策」。不需要提供姓名或学号。遇到追问时，在原问题里补充信息再提交。

回答下方只展示引用的校方文件。点击文件标题访问原网页，展开「查看原文摘录」核对具体条款。页面将本次答案引用的资料从 1 开始连续编号，保留原始链接和摘录。材料不足时请向负责办理的部门核实。

## 接口与验证

Gradio 只向 `POST /ask` 发送 question，使用后端默认的混合检索与精排。页面没有检索选项或开发者模式。历史实验与服务端接口测试保持独立。

```bash
uv run --locked pytest -q tests/test_day16.py tests/test_api.py tests/test_live_backend.py
uv run --locked pytest -q
```
