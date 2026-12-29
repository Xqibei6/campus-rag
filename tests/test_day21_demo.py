import httpx
import pytest

from scripts.day21_demo import explain, run


def result():
    return dict(action="answer", answer="请到服务台办理。 [2]", backend="snapshot",
                hits=[dict(chunk_id="x"), dict(chunk_id="y")],
                citations=[dict(number=2, chunk_id="y", title="办事指南", url="https://example.org")],
                stages=[dict(name="dense", ids=["x"]), dict(name="bm25", ids=["y", "x"])])


def test_trace_preserves_sparse_reference_and_missing_ranks():
    output = list(explain(result()))
    assert output[-2].startswith("[2] 办事指南")
    assert "dense=未入榜" in output[-1] and "bm25=1" in output[-1]


@pytest.mark.parametrize("n", [True, 0, 1, 3])
def test_incorrect_reference_fails(n):
    data = result()
    data["citations"][0]["number"] = n
    with pytest.raises(ValueError, match="引用编号"):
        list(explain(data))


def test_clarification_without_references():
    data = dict(result(), action="clarify", answer="请补充年级", citations=[])
    assert "没有返回引用" in list(explain(data))[-1]


@pytest.mark.parametrize("detail,hint", [("等待队列已满，请稍后重试", "等待已有请求"),
                                       ("生成服务不可用", "检查生成服务")])
def test_health_ok_does_not_imply_answer_available(detail, hint):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json=dict(status="ok", busy=False))
        assert request.url.path == "/inspect"
        return httpx.Response(503, json=dict(detail=detail))

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(SystemExit, match=hint):
            run(client, "场地在哪里？")
