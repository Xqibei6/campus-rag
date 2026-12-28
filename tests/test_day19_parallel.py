import pytest

from scripts.day19_parallel import timeline


@pytest.mark.parametrize("second_ttft,expected", [(60, 330), (390, 0), (450, -60)])
def test_pair_overlap_uses_common_clock(second_ttft, expected):
    a = dict(start=10, ttft_ms=50, end=10.4)
    b = dict(start=10.01, ttft_ms=second_ttft, end=10.8)
    for rows in ([a, b], [b, a]):
        assert timeline(rows)["overlap_ms"] == pytest.approx(expected)


@pytest.mark.parametrize("rows", [[], [{}], [{}, {"error": "timeout"}]])
def test_incomplete_pair_does_not_count_as_queued(rows):
    with pytest.raises(ValueError):
        timeline(rows)
