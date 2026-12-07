"""A Redis master that stops answering holds up only the work that needs Redis.

#35628: with `WEBSOCKET_MANAGER=redis`, the socket cleanup loops (and a tab's connect, usage,
heartbeat and disconnect) reached Redis through the synchronous client on the event loop. While
a Sentinel master stopped answering (a lost host, a partition, a frozen process), every request
on the instance waited, `/health` included, until the Redis call timed out.

The instance runs on a real master behind a real Sentinel, and has run long enough to hold both
cleanup locks. The master is stalled with `DEBUG SLEEP` while `/health` is asked every 100 ms;
each answer has to come within a second. The rounds stall it on an instance with no tab open,
beside a tab reporting a generating chat every second, while a tab sends its heartbeat and while
a tab opens; each tab round then checks that the tab's next event still lands in the pools. The
control asks the same with nothing stalled.

Discriminates: fails on dev f1bcf9369 in every stalled round (health waits out the stall behind
the cleanup loops). Here a tab's events reach the pools only after its sign-in check, which waits
on the same master, so the handler half of the fix is not separated by these rounds: it shows
when that check gives up first, during a real Sentinel failover.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import httpx
import pytest
import redis

from harness.actors import create_user
from harness.instance import free_port
from harness.socket_client import connected

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

SERVICE = "mymaster"
STALL_SECONDS = 4
# tab events in the rounds are sent this long into the stall
EVENT_AT = 1.5
HEALTH_TIMEOUT = 1.0
LOCK_TIMEOUT = 2


def _wait_until(condition: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.25)
    return condition()


def _answers(port: int) -> bool:
    client = redis.Redis(port=port, socket_connect_timeout=1)
    try:
        return bool(client.ping())
    except redis.exceptions.RedisError:
        return False
    finally:
        client.close()


def _start(command: list[str], port: int) -> subprocess.Popen:
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if not _wait_until(lambda: _answers(port), timeout=10):
        process.terminate()
        pytest.fail(f"{command[0]} did not start on port {port}")
    return process


@pytest.fixture(scope="module")
def sentinel_setup() -> Iterator[tuple[int, int]]:
    """A master and a Sentinel watching it; yields their ports."""
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.skip("needs a redis-server binary on PATH")
    workdir = Path(tempfile.mkdtemp(prefix="owui-stalled-master-"))
    master_port, sentinel_port = free_port(), free_port()
    config = workdir / "sentinel.conf"
    config.write_text(
        f"port {sentinel_port}\nbind 127.0.0.1\ndir {workdir}\n"
        f"sentinel monitor {SERVICE} 127.0.0.1 {master_port} 1\n"
        f"sentinel down-after-milliseconds {SERVICE} 600000\n"
    )
    started: list[subprocess.Popen] = []
    try:
        started.append(
            _start(
                [
                    binary,
                    "--port",
                    str(master_port),
                    "--bind",
                    "127.0.0.1",
                    "--save",
                    "",
                    "--dir",
                    str(workdir),
                    "--enable-debug-command",
                    "local",
                ],
                master_port,
            )
        )
        started.append(_start([binary, str(config), "--sentinel"], sentinel_port))
        yield master_port, sentinel_port
    finally:
        for process in reversed(started):
            process.terminate()
            process.wait(timeout=10)
        shutil.rmtree(workdir, ignore_errors=True)


@pytest.fixture(scope="module")
def sentinel_instance(instance_with, sentinel_setup):
    master_port, sentinel_port = sentinel_setup
    url = f"redis://{SERVICE}:6379/0"
    instance = instance_with(
        {
            "REDIS_URL": url,
            "REDIS_SENTINEL_HOSTS": "127.0.0.1",
            "REDIS_SENTINEL_PORT": str(sentinel_port),
            "WEBSOCKET_MANAGER": "redis",
            "WEBSOCKET_REDIS_URL": url,
            "WEBSOCKET_SENTINEL_HOSTS": "127.0.0.1",
            "WEBSOCKET_SENTINEL_PORT": str(sentinel_port),
            "WEBSOCKET_REDIS_LOCK_TIMEOUT": str(LOCK_TIMEOUT),
        }
    )
    store = redis.Redis(port=master_port, decode_responses=True)
    try:
        locks = ("open-webui:usage_cleanup_lock", "open-webui:session_cleanup_lock")
        assert _wait_until(lambda: all(store.get(lock) for lock in locks), timeout=20), (
            "the instance never took its cleanup locks"
        )
    finally:
        store.close()
    return instance


def _is_stalled(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5) as connection:
            connection.settimeout(0.15)
            connection.sendall(b"PING\r\n")
            connection.recv(16)
            return False
    except TimeoutError:
        return True
    except OSError:
        return False


def _slowest_health(instance, seconds: float) -> float:
    """Ask /health every 100 ms for `seconds`; the longest wait for an answer."""
    waits: list[float] = []
    failures: list[str] = []

    def ask() -> None:
        started = time.perf_counter()
        try:
            answer = httpx.get(f"{instance.base_url}/health", timeout=30.0)
            if answer.status_code != 200:
                failures.append(f"HTTP {answer.status_code}: {answer.text[:200]}")
        except httpx.HTTPError as error:
            failures.append(str(error))
        finally:
            waits.append(time.perf_counter() - started)

    askers = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        asker = threading.Thread(target=ask)
        asker.start()
        askers.append(asker)
        time.sleep(0.1)  # pace /health probes every 100 ms across the stall
    for asker in askers:
        asker.join()
    assert waits, "no /health probes ran during the stall window"
    assert not failures, f"/health failed during the stall: {failures[:5]}"
    return max(waits)


def _slowest_health_while_stalled(instance, setup, during=None) -> float:
    """Stall the master and ask /health through the stall; `during` runs EVENT_AT into it."""
    master_port, _ = setup

    def _sleep_master() -> None:
        client = redis.Redis(port=master_port)
        try:
            client.execute_command("DEBUG", "SLEEP", STALL_SECONDS)
        finally:
            client.close()

    stall = threading.Thread(target=_sleep_master)
    timer = threading.Timer(EVENT_AT, during) if during is not None else None
    stall.start()
    try:
        assert _wait_until(lambda: _is_stalled(master_port), timeout=2), (
            "DEBUG SLEEP never stalled the Redis master"
        )
        if timer is not None:
            timer.start()
        return _slowest_health(instance, STALL_SECONDS + 1)
    finally:
        if timer is not None:
            timer.cancel()
            if timer.ident is not None:
                timer.join(timeout=30)
        stall.join(timeout=STALL_SECONDS + 10)


def _session(master_port: int, sid: str) -> dict | None:
    store = redis.Redis(port=master_port)
    try:
        raw = store.hget("open-webui:session_pool", sid)
        return json.loads(raw) if raw else None
    finally:
        store.close()


def _wait_for_session(master_port: int, tab) -> None:
    """Stall only once the tab's own connect has reached the session pool."""
    assert _wait_until(lambda: _session(master_port, tab.sid) is not None, timeout=10), (
        "the tab never reached the session pool"
    )


def test_health_answers_with_nothing_stalled(sentinel_instance):
    """Control: the bound is easy to meet on this instance."""
    slowest = _slowest_health(sentinel_instance, STALL_SECONDS)
    assert slowest < HEALTH_TIMEOUT, f"health took {slowest:.2f}s with nothing stalled"


def test_health_answers_while_the_master_stalls(sentinel_instance, sentinel_setup):
    slowest = _slowest_health_while_stalled(sentinel_instance, sentinel_setup)
    assert slowest < HEALTH_TIMEOUT, (
        f"health took {slowest:.2f}s while the Redis master was silent: the socket cleanup "
        "waited on Redis on the event loop (#35628)"
    )


def test_health_answers_while_the_master_stalls_beside_a_generating_chat(
    sentinel_instance, sentinel_setup
):
    master_port, _ = sentinel_setup
    account = create_user(sentinel_instance)
    with connected(account) as tab:
        _wait_for_session(master_port, tab)
        stop = threading.Event()

        def report_usage() -> None:
            while not stop.is_set():
                tab.client.emit("usage", {"model": "stalled-master-model", "chat_id": "chat"})
                stop.wait(1)

        reporter = threading.Thread(target=report_usage, daemon=True)
        reporter.start()
        try:
            slowest = _slowest_health_while_stalled(sentinel_instance, sentinel_setup)
        finally:
            stop.set()
            reporter.join()
        tab.call("usage", {"model": "stalled-master-model", "chat_id": "chat"})
        with sentinel_instance.client() as admin:
            usage = admin.get("/api/usage")
            assert usage.status_code == 200, usage.text
            in_use = usage.json()["model_ids"]
    assert slowest < HEALTH_TIMEOUT, (
        f"health took {slowest:.2f}s while the Redis master was silent and a chat was "
        "generating (#35628)"
    )
    assert "stalled-master-model" in in_use, "the generating chat's model no longer shows as in use"


def test_health_answers_while_the_master_stalls_and_a_tab_sends_its_heartbeat(
    sentinel_instance, sentinel_setup
):
    master_port, _ = sentinel_setup
    account = create_user(sentinel_instance)
    with connected(account) as tab:
        _wait_for_session(master_port, tab)
        slowest = _slowest_health_while_stalled(
            sentinel_instance, sentinel_setup, during=lambda: tab.client.emit("heartbeat", {})
        )
        # a heartbeat during the outage may be lost; the next one has to land
        stall_ended_at = int(time.time())
        tab.call("heartbeat", {})
        last_seen_at = (_session(master_port, tab.sid) or {}).get("last_seen_at", 0)
        assert last_seen_at >= stall_ended_at, (
            "the tab's heartbeat after the stall was not recorded"
        )
    assert slowest < HEALTH_TIMEOUT, (
        f"health took {slowest:.2f}s while the Redis master was silent and a tab sent its "
        "heartbeat (#35628)"
    )


def test_health_answers_while_the_master_stalls_and_a_tab_opens(sentinel_instance, sentinel_setup):
    master_port, _ = sentinel_setup
    account = create_user(sentinel_instance)
    opened = threading.Event()
    done = threading.Event()

    tabs = []

    def open_tab() -> None:
        with connected(account) as tab:
            tab.client.emit("user-join", {"auth": {"token": account.token}})
            tabs.append(tab)
            opened.set()
            done.wait(30)

    opener = threading.Thread(target=open_tab, daemon=True)
    try:
        slowest = _slowest_health_while_stalled(
            sentinel_instance, sentinel_setup, during=opener.start
        )
        assert opened.wait(30), "the tab never opened"
        # its first write may be lost to the outage; its heartbeat puts it back
        tabs[0].call("heartbeat", {})
        assert _session(master_port, tabs[0].sid) is not None, (
            "the tab opened during the stall is missing from the session pool after its heartbeat"
        )
    finally:
        done.set()
        if opener.is_alive():
            opener.join(timeout=30)
    assert slowest < HEALTH_TIMEOUT, (
        f"health took {slowest:.2f}s while the Redis master was silent and a tab opened (#35628)"
    )
