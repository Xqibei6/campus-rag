import io
import json
from hashlib import sha256

import pytest

from scripts.day14_ranks import RUNS, export, load_runs
from scripts.day14_ablation import statistics


def reports(tmp_path):
    cases = [{"id": key, "expected_action": "answer", "spans": [{}, {}]}
             for key in ("T01", "N01")]
    digest = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    for name in RUNS:
        rows = [{"id": c["id"], "action": "answer", "ids": ["a"], "ranks": [1, None], "ms": 2}
                for c in cases if name.startswith("all") or c["id"].startswith("T")]
        stages = dict.fromkeys(("dense", "bm25", "rrf", "rerank"), rows)
        if name.startswith("transfer"):
            stages["combined"] = rows
        data = {"config": {"dev_sha256": digest}, "stages": stages,
                "overlap": int(name.split("_")[-1]),
                "summary": dict.fromkeys(stages, statistics(rows))}
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    return cases


def test_export_separates_unranked_and_not_evaluated(tmp_path):
    cases = reports(tmp_path)
    output = io.StringIO()
    export(load_runs(tmp_path, cases), output)
    rows = output.getvalue().splitlines()
    assert len(rows) == 5
    assert rows[2] == "T01,answer,2,,,,,,,,"
    assert rows[-1] == "N01,answer,2,,,,,NA,NA,,"


@pytest.mark.parametrize("problem", ["version", "rank", "summary", "missing"])
def test_no_silent_joins_across_invalid_reports(tmp_path, problem):
    cases = reports(tmp_path)
    path = tmp_path / "all_500_25.json"
    data = json.loads(path.read_text())
    if problem == "version":
        data["config"]["dev_sha256"] = "other"
    elif problem == "rank":
        data["stages"]["rrf"][0]["ranks"][0] = 2
    elif problem == "summary":
        data["summary"]["dense"]["median_ms"] = -1
    else:
        data["stages"]["dense"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_runs(tmp_path, cases)
