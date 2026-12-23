# Day 6 · 在 WSL 使用本地 Milvus

在 Docker Desktop 已启动且启用 Ubuntu 集成的前提下，从项目根目录执行。先用 `docker version` 确认能看到 Server，随后启动服务。

```bash
uv sync --locked
docker compose config --quiet
docker compose up -d --wait --wait-timeout 110 milvus
docker compose ps
docker compose exec -T milvus curl -fsS http://127.0.0.1:9091/healthz
```

容器状态应为 healthy，健康检查返回 OK。再从 WSL 连接查询端口。以下命令只读取服务版本和集合列表。

```bash
uv run --locked python - <<'PY'
from pymilvus import MilvusClient

client = MilvusClient(uri="http://127.0.0.1:19530", timeout=8)
try:
    print(client.get_server_version(timeout=5))
    print(client.list_collections(timeout=5))
finally:
    client.close()
PY
```

空库返回 `[]`。如连接失败，先检查 `docker compose ps` 和 `docker compose logs --tail 80 milvus`。如拉取镜像遇到 unexpected EOF，先用 `docker compose pull milvus` 重试，再执行启动命令。

## 组件与数据

- [Compose 配置](../compose.yaml)沿用[官方单容器部署](https://milvus.io/docs/v2.6.x/install_standalone-docker.md)的 Standalone 模式，使用内嵌 etcd 管理元数据，本地存储保存数据文件，无需单独运行 MinIO。服务端与客户端版本参照 [Milvus 2.6.27 发布说明](https://github.com/milvus-io/milvus/releases/tag/v2.6.27)。
- 客户端通过本机回环地址 19530 连接。容器内部的健康检查端口 9091 和 etcd 端口 2379 不发布到宿主机。当前配置只用于本机开发，未启用账号认证。
- `campus-rag_milvus-data` 是 Docker 命名卷，挂载到 `/var/lib/milvus`。用 `docker compose stop milvus` 停止，按上面的启动命令恢复。不要运行会删除卷的 `docker compose down -v`。卷保留不等于备份，Docker 数据盘被重置时需要从独立保存的源数据和向量重建。
- 目前是单机部署，不具备多节点故障切换。阶段 09 记录了正式入库后的重启验证。

## 三条样本的连接验证

用 [Day 5](day5_vectors.md) 的 `day5_sample.npz`，按 chunk_id 从本地 `chunks.jsonl` 查原文。只在临时集合写入三条原文、块 ID 和向量。以 T01 向量搜索全部三条，逐条同 NumPy 比对，完成后清理临时集合。

[FLAT](https://milvus.io/docs/v2.6.x/flat.md) 做精确搜索，[IP](https://milvus.io/docs/v2.6.x/metric.md) 计算内积。问题和片段已经 L2 归一化，结果可直接同 Day 5 点积对照。小样本用于验证读写路径，不衡量索引性能。

| 排名 | 条款 | 原行号 | Milvus | NumPy |
|---|---|---:|---:|---:|
| 1 | 转入 | 2 | 0.66870880 | 0.66870880 |
| 2 | 转出 | 0 | 0.63114786 | 0.63114792 |
| 3 | 请假 | 1 | 0.56122106 | 0.56122106 |

三条的排名、块 ID 和原文均一致。分数最大绝对差约 5.96×10⁻⁸，小于本次比较容差 10⁻⁵。993 条全库结果见阶段 09。

## 正式集合的初始化

服务健康后，在 WSL 项目根目录运行以下命令。它只创建、检查和加载集合，不写入业务记录。

```bash
uv run --locked python -m app.retrieval.milvus_store
```

[初始化模块](../app/retrieval/milvus_store.py)使用 `campus_chunks_v1`、手动主键、关闭动态字段。集合已存在时校验字段类型、可空性、长度、维度、主键与 FLAT/IP 索引。发现不兼容或连接失败就报错，不会自动删库或替换数据。配置变动时先检查差异，必要时使用新集合验证迁移。重复初始化安全；重复写入和清理过期记录需要单独处理。

### 一条记录对应一个文本块

[映射函数](../app/ingestion/milvus_rows.py)接收已对齐的块、文档和向量。调用方需要先核对 Day 5 快照哈希、模型及版本，并按 `chunk_id` 核对向量行。函数会检查文档身份、原件版本、向量形状和归一化情况。仅靠这些检查无法发现所有语义错配。

| 用途 | 字段 | 设计依据 |
|---|---|---|
| 定位 | `chunk_id`、`doc_id`、`source_id` | 块 ID 是主键。同一文档有多块，来源 ID 还可关联通知与附件。 |
| 证据 | `text`、`citation` | 原文与向量放在同一行。JSON 保留标题、链接、父页面、发布时间、适用范围、章节、页码、段落和偏移。 |
| 过滤 | `topic`、`publisher`、`applicable_grade`、`direction` | 发布单位不必然等于适用学院。未知年级保留为空。仅当主题是转专业且唯一章节明确写出转入或转出流程时才标方向。 |
| 版本 | `document_sha256`、`embedding_input_sha256`、`embedding_revision` | 区分原件字节、编码输入和模型版本。Day 5 只编码原文，输入摘要按 UTF-8 原文计算。切分或版本变化可能产生新主键，需另行清理过期记录。 |
| 检索 | `embedding` | BGE-M3 输出的 1024 维单位向量，与 NumPy 基线一致。 |

一次本地集成检查使用独立临时集合，按 128 条分批写入 993 个块，再执行初始化。集合 ID 和记录数保持不变，逐条读回核对 13 个字段，向量比较使用 NumPy allclose。966 条年级为空，4 条标为转入，2 条标为转出。临时集合已清理。这项检查不覆盖重复入库、跨版本更新或重启持久化。

## 阶段 06 · 发布完整知识库

在 WSL 项目根目录运行。需要已有的 [Day 5 快照](day5_vectors.md)，不会重新编码文档。严禁把一份文档或部分分片当成全库发布。读端使用固定别名 `campus_chunks`，不要固定读取首次发布的物理集合 `campus_chunks_v1`。

```bash
uv run --locked python -m app.ingestion.import_snapshot
```

[导入入口](../app/ingestion/import_snapshot.py)先按报告验证文档和块文件的 SHA-256、模型、版本、向量形状和行号对应的块 ID。快照中的文本和向量仍需来自同一次可信编码，旧报告没有为 npz 提供独立校验值。程序不能识别仅交换向量值却保持 ID 原位的所有错误。

首次发布按 128 条一批写入空集合，刷新后强一致读回，核对数量、主键、向量和其余字段，再创建查询别名。本次 993 条分 8 批，第二次运行读回一致，跳过写入。新客户端通过别名核对到 21 个文档 ID、993 个不同块 ID 和 993 个匹配的输入摘要。

快照不同则创建独立新集合，通过全部校验后才[切换别名](https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Collections/alter_alias.md)。写入期间旧库继续提供查询。切换前失败时保留旧别名；切换请求超时或切换后验证失败时，先检查别名真实指向。旧集合和失败的候选集合保留供检查，没有自动删除策略。数据量增长后需要限制版本数量和磁盘占用。当前是单机完整快照发布，文件锁只保护本工作区的命令行入口，未解决多机并发写入。

### 可复跑的对照实验

```bash
uv run --locked python -m scripts.day6_check
```

[实验](../scripts/day6_check.py)在独立的随机名称下使用 2025 级学院转专业通知正文 10 块、请假指南 3 块。为隔离旧块残留，用保留前 7 个原主键模拟文档缩短。真实文档字节变化时，本项目的切块 ID 可能全部改变。脚本只清理自己的测试集合及别名，结果写入本地 `logs/day6-check.json`。

| 操作 | 实测 |
|---|---|
| 相同 10 个主键执行两轮 [upsert](https://milvus.io/docs/v2.6.x/upsert-entities.md) | 仍为 10 条 |
| 仅 upsert 前 7 条 | 仍为 10 条，旧的 3 条未退出 |
| 新集合写入 4 条后，在发送第二批前触发异常 | 候选集合有 4 条，读端仍可读旧版全部 10 条 |
| 重新发布 7 条并切换 | 读端恰好 7 条，旧版仍可回查 |
| 加入另一份文档，再撤下 | 读端从 7 条增至 10 条，再回到 7 条 |

这是应用层中断实验，未模拟断电或数据库故障。正式库重启验证、检索排名对照与过滤测试另行记录。

## 阶段 08 · 过滤对检索排名的影响

[正式检索接口](../app/retrieval/search.py)沿用练习的单问题查询方式。调用方可显式传入主题、年级、发布单位、方向。默认不加过滤。年级接受多个值，同时保留年级未知的资料。主题、发布单位和方向采用精确匹配，传入方向时会排除方向为空的通用规定。数据库错误会抛出异常，无匹配时返回空列表。

```python
from app.retrieval.search import MetadataFilter, search_chunks

filters = MetadataFilter(topic="转专业", grades=(2025,))
hits = search_chunks(client, query, 5, filters=filters)
```

先完成正式入库，再运行 `uv run --locked python -m scripts.day6_filters`。[对照脚本](../scripts/day6_filters.py)复用 Day 5 的问题和文本向量，向量维度、内积度量、语料保持不变。对六道转专业开发题手动给定条件，按来源与原文短语定位目标。脚本独立用 Python 计算符合条件的候选和分数，对照 Milvus 的返回数量、主键归属与分数，绝对容差 1e-5。每次运行覆盖本机 `data/processed/day6_filters.json`。本次没有训练或验证自动提取条件的模块，这六题也不代表整个知识库的准确率。

表格记录目标证据在前五名中的位置。斜线分隔同一问题的不同证据。未进表示仍在候选范围但排在第五名之后，排除表示不满足过滤条件。最后一列在主题和年级基础上增加严格方向限制。

| 题目和目标 | 无过滤 | 仅年级 | 仅主题 | 主题与年级 | 再限方向 |
|---|---|---|---|---|---|
| T01 转入截止 | 2 | 1 | 2 | 1 | 1 |
| T02 转出截止 | 1 | 1 | 1 | 1 | 1 |
| T07 电子版材料 | 4 | 3 | 2 | 1 | 1 |
| T08 2023 级 / 2025 级截止 | 2 / 4 | 2 / 4 | 2 / 3 | 2 / 3 | 1 / 2 |
| T09 修改志愿 / 成绩材料 | 1 / 未进 | 1 / 未进 | 1 / 未进 | 1 / 未进 | 排除 / 1 |
| T12 2023 级网报截止 | 1 | 1 | 1 | 1 | 1 |

- T07 从 993 条缩小到 26 条后，正确片段从第 4 升至第 1。进入前五的事实没变，排名有改善。
- T08 同时需要两个年级。故意只保留 2025 级和未知年级时，2023 级的条款被排除，前五只覆盖一项。
- T09 额外将 K 扩大到 20。无过滤时成绩材料排第 15，主题和年级过滤后排第 9，教务处的修改志愿条款均在第 1。再限转入时只剩 2 个候选，通用条款方向为空，无法靠扩大 K 恢复。跨文件问题先保留通用资料，避免用一个子问题的方向限制整个查询。

## 阶段 09 · 对照 NumPy 并验证重启

在完成正式入库后，从项目根目录执行。先确认该服务可以短暂停机。保留原容器和命名卷，两次查询之间不要运行入库脚本。以下命令会更新本地验收报告。

```bash
uv run --locked python -m scripts.day6_parity
uv run --locked python -m scripts.day6_filters
cp logs/day6-parity.json logs/day6-parity-before.json
cp data/processed/day6_filters.json logs/day6-filters-before.json
docker compose restart milvus
docker compose up -d --no-recreate --wait --wait-timeout 110 milvus
uv run --locked python -m scripts.day6_parity
uv run --locked python -m scripts.day6_filters
diff -q logs/day6-parity-before.json logs/day6-parity.json
diff -q logs/day6-filters-before.json data/processed/day6_filters.json
```

[对照脚本](../scripts/day6_parity.py)新建客户端，通过别名读取正式库。先按主键将每行的所有字段与本地快照比较，再用 Day 5 保存的查询向量调用正式检索接口。以同次编码产生的 NumPy `top5.json` 为参照，要求前五主键集合相同，逐个主键核对分数、正文、来源和引用。允许绝对分差不超过 10⁻⁵ 的候选换位，单列换位位置。若同分恰好跨过第 5 名使集合变化，脚本报错，需扩大检索范围核查边界。最后两条 diff 命令做更严格的重启前后比较，无差异时没有输出。

| 核对项 | 本机实测 |
|---|---|
| 别名与内容 | 重启前后 `campus_chunks` 均指向 `campus_chunks_v1`，993 条记录逐字段相同 |
| Milvus 对比 Day 5 NumPy | 13/13 题前五主键集合一致，12/13 题顺序完全一致，63/65 个位置相同 |
| 按主键核对 | 65 次命中的正文、来源和引用一致，分数最大绝对差约 1.19 × 10⁻⁷ |
| Milvus 重启前后 | 13 题的完整对照报告和 34 组过滤结果均无变化 |

L03 第 4、5 名是两段相同的正文，主键不同。按主键前缀对照，`c1286d43` 和 `b7f06b7d` 在 NumPy 报告中分别为 0.548885107 和 0.548885047，Milvus 中同为 0.548885107，返回顺序相反。两条都进入前五。若只保留四条，边界处的主键就值得单独复查。重启前后的 Milvus 顺序相同。

这次实验验证了检索实现的一致性和单容器正常重启后的可读性。没有测试数据卷丢失、断电恢复或多节点容灾。政策证据是否齐全还需用人工标注评估，例如 T09 在两套无过滤检索的前五中都缺少成绩材料。
