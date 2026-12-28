from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import monotonic, sleep
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from app.api import create_app
from app.service import inference_deadline, stage


def wait_count(app, count):
    deadline = monotonic() + 3
    while app.state.admitted != count:
        assert monotonic() < deadline
        sleep(.005)


def post(client, question):
    return client.post("/retrieve", json={"question": question}).status_code


def test_default_two_active_two_waiting_and_recovery():
    release = Event()
    seen = []
    both_started = Event()

    def block(question):
        seen.append(question)
        if len(seen) == 2:
            both_started.set()
        assert release.wait(5)
        return []

    service = Mock()
    service.retrieve.side_effect = block
    app = create_app(lambda: service)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=4) as pool:
        try:
            pending = [pool.submit(post, client, str(i)) for i in range(4)]
            wait_count(app, 4)
            assert client.get("/health").json()["busy"]
            assert post(client, "overflow") == 503
            assert both_started.wait(2)
            assert len(seen) == 2
        finally:
            release.set()
        assert [f.result() for f in pending] == [200] * 4
        assert sorted(seen) == ["0", "1", "2", "3"]
        wait_count(app, 0)
        assert post(client, "recovered") == 200
    service.close.assert_called_once()


def test_queued_timeout_never_executes_and_running_timeout_keeps_slot():
    started, release = Event(), Event()

    def block(question):
        started.set()
        assert release.wait(5)
        return []

    service = Mock()
    service.retrieve.side_effect = block
    app = create_app(lambda: service, workers=1, queue_size=1, timeout=.3)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        try:
            first = pool.submit(post, client, "active")
            assert started.wait(2)
            assert post(client, "waiting") == 504
            assert first.result() == 504
            wait_count(app, 1)
            assert client.get("/health").json()["busy"]
        finally:
            release.set()
        wait_count(app, 0)
        service.retrieve.assert_called_once_with("active")
        assert post(client, "new") == 200


def test_expired_stage_does_not_run_or_leak_lock():
    lock = Lock()
    token = inference_deadline.set(monotonic() - 1)
    try:
        with pytest.raises(TimeoutError):
            with stage(lock):
                pytest.fail("expired")
    finally:
        inference_deadline.reset(token)
    assert not lock.locked()


@pytest.mark.parametrize("workers,queue", [(0, 1), (1, -1), (True, 2), (1, 1.5)])
def test_bad_capacity(workers, queue):
    with pytest.raises(ValueError):
        create_app(workers=workers, queue_size=queue)
