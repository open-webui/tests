"""Dependency smoke: what two instances share through Redis, driven through redis-py.

With `REDIS_URL` and `WEBSOCKET_MANAGER=redis` Open WebUI keeps its cross-instance state in Redis
through redis-py's asyncio client: sign-in attempts are counted per email with `INCR`, `EXPIRE`
and `MGET`, so a limit reached on one instance holds on every other, the socket session pool is a
Redis hash every instance reads, running replies are listed in a hash and a set per chat written
through pipelines, and a note's live edits are a Redis list (`RPUSH`, `LRANGE`) any instance can
rebuild the document from. python-socketio's `AsyncRedisManager` carries emits and disconnects
between the instances over pub/sub. A sign-out is kept only in the shared database since dev
eb54f4e69b, so the other instance refuses the token without asking Redis. `/ready` pings Redis.
A `rediss://` URL speaks TLS, with the authority named in the URL (`harness.tls_authority`).

Two instances here share one database and one `redis-server`; the other Redis paths are driven
by integration/chat/test_redis_task_commands.py (a stop over pub/sub, a restart, a Redis
Cluster), integration/chat/test_socket_cleanup_locks.py (locks and the session pool sweep),
integration/resilience/test_redis_sentinel_failover.py (Sentinel) and
integration/chat/test_socket_delivery_across_instances.py (streams across instances).

Discriminates: passes on dev 675336f448. In a backend copy, a sign-in limiter that counts in
memory instead of Redis fails the sign-in test, a count stored without its expiry fails it too,
`disconnect` answered by python-socketio's pub/sub manager without acting (patched in at import)
fails the cross-instance sign-out, and so does a sign-out that only disconnects the sockets, a
task saved without its chat's set fails the task listing, a note update not pushed to Redis fails
the note test, a readiness check that skips the ping fails the readiness test and a Redis client
that drops the URL's CA file fails the TLS test.
"""

from __future__ import annotations

import contextlib
import dataclasses
import shutil
import subprocess
import time
import uuid
from typing import Callable, Iterator

import httpx
import pytest
import redis

from harness import backends
from harness.actors import Actor, create_user
from harness.chat import wait_for_reply
from harness.inflight import start_slow_reply
from harness.instance import LaunchedInstance, free_port
from harness.socket_client import connected
from harness.tls_authority import issue_certificate

pytestmark = [pytest.mark.depcheck, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

KEY_PREFIX = "open-webui"
WAIT = 15.0
ALLOWED_SIGN_INS = 15


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    with backends.redis_server() as url:
        yield url


@pytest.fixture(scope="module")
def pair(redis_url, instance_with) -> tuple[LaunchedInstance, LaunchedInstance]:
    """Two instances on one database and one Redis."""
    shared = {"REDIS_URL": redis_url, "WEBSOCKET_MANAGER": "redis"}
    first = instance_with({**shared, "WEBUI_NAME": "first"})
    second = instance_with({**shared, "WEBUI_NAME": "second", "DATABASE_URL": first.database_url})
    return first, second


def _on(instance: LaunchedInstance, account: Actor) -> Actor:
    """The same account, talking to another instance."""
    return dataclasses.replace(account, base_url=instance.base_url)


def _eventually(condition: Callable[[], bool], timeout: float = WAIT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return condition()


def _sign_in(instance: LaunchedInstance, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{instance.base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )


def _sign_in_counts(redis_url: str, email: str) -> dict[str, int]:
    """The Redis keys counting sign-ins for `email`, each with the seconds it has left."""
    with redis.Redis.from_url(redis_url) as client:
        keys = client.scan_iter(match=f"{KEY_PREFIX}:*{email}*")
        return {key.decode(): client.ttl(key) for key in keys}


def test_failed_sign_ins_on_one_instance_count_on_the_other(pair, redis_url):
    first, second = pair
    account = create_user(first)

    # the account's own sign-in when it was added counts too, so guess until the first cuts it off
    answers: list[int] = []
    while len(answers) <= ALLOWED_SIGN_INS and 429 not in answers:
        answers.append(_sign_in(first, account.email, f"guess-{len(answers)}").status_code)
    blocked = _sign_in(second, account.email, account.password)
    counts = _sign_in_counts(redis_url, account.email)

    assert answers[-1] == 429, f"wrong passwords were never cut off: {answers}"
    assert blocked.status_code == 429, (
        "the other instance let the right password in after the first cut off the wrong ones "
        f"({blocked.status_code})"
    )
    assert counts, "the failed sign-ins were never counted in Redis"
    assert all(seconds > 0 for seconds in counts.values()), (
        f"the sign-in count never expires from Redis: {counts}"
    )


def test_signing_out_on_one_instance_ends_the_session_on_the_other(pair):
    first, second = pair
    account = create_user(first)
    token = account.token

    with connected(_on(second, account)) as tab:
        with account.client() as client:
            signed_out = client.post("/api/v1/auths/signout")

        assert signed_out.status_code == 200, signed_out.text
        assert _eventually(lambda: not tab.client.connected), (
            "the tab on the other instance kept its socket after the sign-out"
        )
    with second.client(token) as client:
        assert client.get("/api/v1/auths/").status_code == 401, (
            "the other instance still accepts the signed-out token"
        )


def test_a_reply_running_on_one_instance_is_listed_by_the_other(pair):
    first, second = pair
    account = create_user(first)

    with account.client() as client, _on(second, account).client() as elsewhere:
        turn = start_slow_reply(client, first.upstream, chunk_delay=0.2)
        listed = elsewhere.get(f"/api/v1/chats/{turn.chat_id}/runs")
        wait_for_reply(client, turn, timeout=30)

        def cleared() -> bool:
            response = elsewhere.get(f"/api/v1/chats/{turn.chat_id}/runs")
            assert response.status_code == 200, response.text
            return response.json()["run_ids"] == []

        done = _eventually(cleared, timeout=5)

    assert listed.status_code == 200, listed.text
    assert len(listed.json()["run_ids"]) == 1, listed.json()
    assert done, "the finished reply is still listed"


def test_a_note_edited_through_one_instance_opens_edited_through_the_other(pair):
    first, second = pair
    account = create_user(first)
    with account.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": f"shared {uuid.uuid4().hex[:8]}", "data": {"content": {"md": ""}}},
        )
    assert created.status_code == 200, created.text
    note_id = created.json()["id"]

    with connected(account) as writer, connected(_on(second, account)) as watcher:
        writer.join_note(note_id)
        watcher.join_note(note_id)
        writer.edit_note(note_id, "tides at noon")
        passed_on = watcher.note_update(note_id)
        with connected(_on(second, account)) as later:
            later.join_note(note_id)
            opened = later.note_state(note_id)

    assert passed_on["document_id"] == f"note:{note_id}"
    assert opened == "<paragraph>tides at noon</paragraph>"


@pytest.fixture
def short_lived_redis(instance_with) -> Iterator[tuple[LaunchedInstance, Callable[[], None]]]:
    """An instance on a Redis of its own, and a way to take that Redis away."""
    with contextlib.ExitStack() as stack:
        url = stack.enter_context(backends.redis_server())
        instance = instance_with({"REDIS_URL": url, "WEBSOCKET_MANAGER": "redis"})

        def stop() -> None:
            with redis.Redis.from_url(url) as client:
                client.shutdown(nosave=True)

        yield instance, stop


def test_ready_answers_while_redis_answers_and_refuses_without_it(short_lived_redis):
    instance, stop_redis = short_lived_redis
    ready = httpx.get(f"{instance.base_url}/ready", timeout=30)

    stop_redis()
    refused = httpx.get(f"{instance.base_url}/ready", timeout=30)

    assert ready.status_code == 200, ready.text
    assert refused.status_code == 503, refused.text
    assert refused.json()["detail"] == "Redis not ready"


@pytest.fixture(scope="module")
def tls_redis_url(tmp_path_factory) -> Iterator[str]:
    """A redis-server that speaks only TLS, and the URL that trusts its authority."""
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.skip("needs a redis-server binary on PATH")
    issued = issue_certificate(tmp_path_factory.mktemp("redis-tls"), "Redis Test CA", ["localhost"])
    port = free_port()
    command = [
        binary,
        *("--port", "0", "--tls-port", str(port), "--bind", "127.0.0.1", "--save", ""),
        *("--tls-cert-file", str(issued.certificate), "--tls-key-file", str(issued.key)),
        *("--tls-ca-cert-file", str(issued.authority), "--tls-auth-clients", "no"),
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    url = f"rediss://localhost:{port}/0?ssl_ca_certs={issued.authority}"
    try:
        with redis.Redis.from_url(url) as client:
            if not _eventually(lambda: _answers(client), timeout=10):
                pytest.fail("the TLS redis-server did not start")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


def _answers(client: redis.Redis) -> bool:
    try:
        return bool(client.ping())
    except redis.exceptions.RedisError:
        return False


def test_an_instance_on_a_tls_redis_keeps_its_sign_in_counts_there(instance_with, tls_redis_url):
    instance = instance_with({"REDIS_URL": tls_redis_url, "WEBSOCKET_MANAGER": "redis"})
    account = create_user(instance)

    wrong = _sign_in(instance, account.email, "not-the-password")
    ready = httpx.get(f"{instance.base_url}/ready", timeout=30)
    counts = _sign_in_counts(tls_redis_url, account.email)

    assert wrong.status_code == 400, wrong.text
    assert ready.status_code == 200, ready.text
    assert counts, "the sign-in was never counted in the TLS Redis"
