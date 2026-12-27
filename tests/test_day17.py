"""Check the deployment contract without starting, stopping or writing to a database."""

import json
import os
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from deploy import cpu_requirements


def test_cpu_export_keeps_pinned_runtime_and_excludes_cuda():
    requirements = cpu_requirements.cpu_requirements()
    assert "gradio==" in requirements and "pymilvus==" in requirements
    assert "--hash=sha256:" in requirements
    for dependency in ("nvidia-", "torch==", "triton==", "pytest=="):
        assert dependency not in requirements


def test_cpu_export_rejects_version_drift(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "uv.lock").write_text('[[package]]\nname="torch"\nversion="0"\n')
    with pytest.raises(ValueError, match="CPU wheel"):
        cpu_requirements.cpu_requirements()


def test_wheel_cache_still_requires_exact_hash(monkeypatch, tmp_path):
    monkeypatch.setattr(cpu_requirements, "cpu_requirements", lambda: "locked")
    monkeypatch.setattr(cpu_requirements.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cpu_requirements.sys, "platform", "linux")
    monkeypatch.setattr(cpu_requirements.sys, "version_info", (3, 11))
    run = Mock()
    monkeypatch.setattr(cpu_requirements.subprocess, "run", run)
    cpu_requirements.install(tmp_path, tmp_path)
    base, torch = run.call_args_list
    assert base.kwargs["input"] == "locked"
    assert "--no-index" in torch.args[0] and "--require-hashes" in torch.args[0]
    assert cpu_requirements.CPU_HASH in torch.kwargs["input"]


def compose(*extra):
    if not shutil.which("docker"):
        pytest.skip("未安装 Docker CLI")
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
        pytest.skip("未启用 Docker Compose")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CAMPUS_", "COMPOSE_"))}
    command = ["docker", "compose", "--env-file", "/dev/null",
               "-f", "compose.yaml", "-f", "compose.app.yaml",
               *extra, "config", "--format", "json"]
    return json.loads(subprocess.check_output(command, env=env))


def test_compose_isolated_network_and_volume():
    config = compose()
    assert config["name"] == "campus-rag-check"
    services = config["services"]
    assert set(services) == {"api", "ui", "milvus"}
    assert not services["milvus"].get("ports")
    assert config["volumes"]["milvus-data"]["name"] == "campus-rag-check_milvus-data"
    for name, port in [("api", "18000"), ("ui", "17860")]:
        [binding] = services[name]["ports"]
        assert (binding["host_ip"], binding["published"]) == ("127.0.0.1", port)
    for name, dep in [("api", "milvus"), ("ui", "api")]:
        assert services[name]["depends_on"][dep]["condition"] == "service_healthy"
    assert services["ui"]["environment"]["CAMPUS_API_URL"] == "http://api:8000"
    assert not services["ui"].get("volumes")
    env = services["api"]["environment"]
    assert env["CAMPUS_OLLAMA_URL"] == "http://host.docker.internal:11434"
    assert env["CAMPUS_DENSE_BACKEND"] == "milvus"


def test_import_is_opt_in_and_snapshot_is_read_only():
    services = compose("--profile", "setup")["services"]
    assert services["seed"]["profiles"] == ["setup"]
    for name in ("api", "seed"):
        service = services[name]
        assert service["environment"]["CAMPUS_MILVUS_URI"] == "http://milvus:19530"
        assert service["user"] == "1000:1000"
        assert all(mount["read_only"] for mount in service["volumes"])
        assert all("/raw" not in mount["source"] for mount in service["volumes"])
