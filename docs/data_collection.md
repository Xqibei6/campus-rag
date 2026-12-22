# Day 2 · 采集学校公开资料

从 [18 个候选来源](../data/sources.jsonl) 开始，先核实一份通知，再整批采集。来源表可提交，原始 HTML、PDF、DOCX 和本机的采集历史均留在 Git 忽略的 `data/raw/`。公开网页也可能含联系方式，后续切块前还需检查与筛除。

## 复现一次采集

在 WSL 的项目根目录运行。先用 `--id` 选一份原文，把终端显示的本地文件和 [学院通知](https://cs.sdufe.edu.cn/info/1014/3733.htm) 对照。

```bash
cd ~/workdir/campus-rag
uv sync --locked
uv run --locked python -m app.ingestion.collect --id cs-transfer-2025
uv run --locked python -m app.ingestion.collect --id cs-transfer-2025
uv run --locked pytest -q
```

首次无缓存时应看到一份 HTML 和一份 DOCX。第二次应有两条 `cached`。对照网页，确认专业表里“单独编班”属于哪一行，再找找转入与转出各自的截止时间。这个检查能发现网页模板和表格造成的漏采。

| 目的 | 在项目根目录执行 |
|---|---|
| 按清单采集全部资料，跳过已缓存的网络请求 | `uv run --locked python -m app.ingestion.collect` |
| 重新访问校网检查某篇是否更新，连同页面中的受支持附件 | `uv run --locked python -m app.ingestion.collect --id cs-transfer-2025 --refresh` |
| 回看本机历次失败和跳过的附件 | `grep -E '"status": "(error\|skipped)"' data/raw/manifest.jsonl` |

## 把一条答案追溯到原文

1. 在 [转专业题](../evaluation/datasets/sdufe_rag_seed.jsonl) 或 [办事与竞赛题](../evaluation/datasets/sdufe_campus_seed.jsonl) 找到 `evidence` 的 URL 和条款。
2. 用 URL 找来源表的 `id`、主题、发布单位和适用范围。年级单独标注，未知字段用 `null` 或留空。例如 [2025 级学院方案](https://cs.sdufe.edu.cn/info/1014/3733.htm) 的页面发布于 2026 年，不能按发布时间推断适用年级。发布单位依据网页标注、署名或公开发布站点整理。
3. 在 `data/raw/manifest.jsonl` 按 `source_id + url + kind` 查最后一条。以本次来源页的 `links` 确定当前附件，附件用 `parent_url` 回溯通知。历史记录包括失败、重新下载与元数据修正，行数不能当作文件数。
4. `status=ok` 时用 `file` 打开原件。网页记录包含标题、`published_at`、正文字符数和表格数。`checked_at` 是采集检查时间（UTC），本地重算沿用原时间。`sha256` 标识原始字节版本。内容相同的文件只存一份，页面动态字段也可能使哈希改变。
5. `error` 查看 `reason`，下次执行时重试失败项。历史成功文件仍在磁盘，不代表刷新成功。仅有 `skipped` 的运行退出码为 0，有 `error` 时为 1。

## 两次真实故障

| 观察 | 怎么区分原因 | 修复和回归 |
|---|---|---|
| 学院和教务处的两个 DOCX 链接返回 HTML | 学院正文内有 0 个下载链接，整页有 1 个。链接路径为 `download.jsp`，用链接文字识别后缀，再看返回字节。首次返回以 `<!DOCTYPE ht` 开头。 | 请求同站附件时附带实际来源页 `Referer`。再验 ZIP 内是否有 `word/document.xml`。实测读到申请表标题和[教务处报名步骤](https://jwc.sdufe.edu.cn/info/1043/5525.htm)。未知格式只记跳过。 |
| 8 份竞赛通知全部缺日期，外层还多算了一张布局表 | 打开[省赛和校赛通知](https://www.sdufe.edu.cn/info/1068/23033.htm)，外层和内层都有 `.v_news_content`。日期在外层之内、内层之前。 | 优先识别内层正文，从正文之前查发布时间。用相同的本地字节重算，8 份都恢复了日期。新模板仍需抽查，不能从正文里的活动时间猜发布日期。 |

[离线回归测试](../tests/test_collect.py) 用模拟响应记录错误、验证重试，并测试隐藏在正文外的附件、截断文件、重复运行和版本变化。测试不依赖学校网站在线。

## 这批数据的边界

- 本次实测有 17 份 HTML、3 份 DOCX、2 份 PDF。其中 1 份 PDF 在来源清单里直接给出，另 1 份来自[转专业管理办法附件](https://jwc.sdufe.edu.cn/info/1013/1502.htm)。该页正文字符数为 0，需读取 PDF。两个 RAR 仅记录链接，不解压。不会自动采集图片、登录页面或整站。
- 每次请求前至少等 1 秒。网络传输异常或 HTTP 500、502、503、504 时，最多发起 3 次请求，依次等待 1、2、4 秒。其他 HTTP 错误和文件格式错误记录后结束本次尝试。只允许清单涉及的 4 个学校 HTTPS 主机，不跟随跳转。每个文件上限 20 MiB。
- PDF 只检查开头和结尾，DOCX 只检查压缩包结构，正文字符数仅供诊断。完整的内容解析和表格还原留给 Day 3。
- 新生案例先选[学工请销假指南](https://student.sdufe.edu.cn/info/1003/3971.htm)，题目限定为 2023 年发布的操作说明。另一篇[毕业离校提醒](https://student.sdufe.edu.cn/info/1093/5679.htm)涉及贷款，无法用来推断新生申请材料。[国赛通知](https://www.sdufe.edu.cn/info/1068/26643.htm)与省赛、校赛分别核对。19 条种子题用于开发，尚未作为独立测试集评分。
