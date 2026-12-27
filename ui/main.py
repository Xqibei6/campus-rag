"""Gradio client for the local CampusRAG API."""

from pathlib import Path
from urllib.parse import quote

import gradio as gr
import httpx

from ui.results import LABELS, compare

ROOT = Path(__file__).parent
EXAMPLES = [
    "山财2025级转专业能填几个志愿？",
    "我想转入山财计科，纸质申请表哪天之前交？",
    "山财2026年手机预报到时申请绿色通道，填写信息后还要传材料吗？",
]


def run(question, mode):
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=70, trust_env=False) as client:
        yield from compare(question, mode, client)


def build():
    with gr.Blocks(title="CampusRAG · 校园政策问答", analytics_enabled=False) as page:
        gr.HTML("""<header class="brand"><div><span class="mark"></span>CampusRAG</div>
            <small>山东财经大学 · 校园政策知识库</small></header>
            <section class="intro"><div class="overline">CAMPUS POLICY ASSISTANT</div>
            <h1>校园政策问答</h1>
            <p>查阅学校公开文件，核对回答和原文出处。</p></section>""", padding=False)
        with gr.Column(elem_id="composer"):
            question = gr.Textbox(lines=2, max_lines=5, max_length=500, show_label=False,
                                  label="校园政策问题", container=False, elem_id="question",
                                  placeholder="输入问题，写明年级、学院或办理事项…")
            with gr.Row(elem_id="toolbar"):
                mode = gr.Radio([(v, k) for k, v in LABELS.items()], value="hybrid",
                                label="检索策略", elem_id="modes", container=False,
                                show_label=False, min_width=290, scale=5)
                send = gr.Button("查询政策  →", elem_id="query", variant="primary",
                                 min_width=134, scale=1)
        output = gr.HTML("", elem_id="output", padding=False)
        gr.HTML('<div class="suggest">试试这些问题<span>点击填入，可修改后查询</span></div>', padding=False)
        with gr.Row(elem_id="examples"):
            for i, text in enumerate(EXAMPLES):
                btn = gr.Button(text, elem_id=f"sample{i}", min_width=230)
                btn.click(lambda t=text: t, outputs=question, queue=False, api_name=False)
        gr.HTML('<div class="foot">单轮问答 · 补充信息时请重新提交完整问题。办理事项以适用年级的校方原文为准。</div>', padding=False)
        gr.on([send.click, question.submit], run, [question, mode], output,
              show_progress="hidden", concurrency_limit=1, api_name=False)
    return page


if __name__ == "__main__":
    art = quote((ROOT / "campus.svg").read_text())
    css = (ROOT / "style.css").read_text().replace("__CAMPUS__", art)
    build().queue(max_size=8).launch(server_name="127.0.0.1", server_port=7860,
                                    share=False, css=css, footer_links=[], ssr_mode=False)
