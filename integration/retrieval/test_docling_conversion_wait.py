"""Regression: with Docling, an upload Docling never finishes stays processing and holds its thread.

open-webui issue #35625: since v0.13.5 Open WebUI submits a file to docling-serve as a task and
polls it until it is done, with no limit on the wait and no timeout on the calls. A task that
stays `started` forever, or a proxy that takes a poll and never answers, leaves the upload
processing for good and its worker thread held until a restart. Enough of them use up the thread
pool, and the whole app stops answering.

A conversion now fails the upload once it runs past the Docling API Timeout of Admin Settings >
Documents (`DOCLING_API_TIMEOUT`, 300 seconds by default), and a call to Docling that gets no
answer fails after that same timeout. The instance here sets the limit to 8 seconds through the
env var and a thread pool of 3, so three stuck uploads would hold every thread.

Discriminates: fails on dev f1bcf9369 (the three stuck uploads hold every thread and the instance
stops answering, the silent upload is still processing at the deadline, the config API has no
Docling timeout to save or read back); passes with the fix for #35625. The slow conversion passes
on both.
"""

from __future__ import annotations

import threading
import time
import uuid

import httpx
import pytest

from harness.actors import admin_of
from harness.docling_server import CONVERT, serve_docling
from harness.listener import json_answer

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

RETRIEVAL_CONFIG = ("/api/v1/retrieval/config", "/api/v1/retrieval/config/update")
CONVERSION_LIMIT_SECONDS = 8
THREADS = 3
ADMIN_LIMIT_SECONDS = 4
DEFAULT_LIMIT_SECONDS = 300
DOCLING_WAIT = {
    "DOCLING_API_TIMEOUT": str(CONVERSION_LIMIT_SECONDS),
    "THREAD_POOL_SIZE": str(THREADS),
}
CONVERTED = "the converted lighthouse report"
STUCK_TASK = "stuck-task"
ANSWER_SECONDS = 15


@pytest.fixture
def docling_instance(instance_with):
    return instance_with(DOCLING_WAIT)


@pytest.fixture
def docling(docling_instance, preserve, listener):
    """The admin's client on an instance whose Docling is `listener`; releases held polls after."""
    preserve(RETRIEVAL_CONFIG, on=docling_instance)
    released = threading.Event()
    with admin_of(docling_instance).client() as client:
        saved = client.post(
            RETRIEVAL_CONFIG[1],
            json={"CONTENT_EXTRACTION_ENGINE": "docling", "DOCLING_SERVER_URL": listener.base_url},
        )
        assert saved.status_code == 200, saved.text
        try:
            yield client, released
        finally:
            released.set()


def serve_stuck_docling(listener) -> None:
    """docling-serve with a task that is accepted and then stays `started` forever."""
    listener.route("POST", CONVERT, json_answer({"task_id": STUCK_TASK, "task_status": "pending"}))
    listener.route(
        "GET",
        f"/v1/status/poll/{STUCK_TASK}",
        json_answer({"task_id": STUCK_TASK, "task_status": "started"}),
    )


def answered(call, *args, **kwargs) -> httpx.Response:
    """A request the instance must answer; stuck uploads holding every thread stop it answering."""
    try:
        return call(*args, timeout=ANSWER_SECONDS, **kwargs)
    except httpx.TimeoutException:
        pytest.fail(f"the instance gave no answer within {ANSWER_SECONDS}s (#35625)")


def upload(client, name: str) -> str:
    """Upload a PDF the way the chat does: processed in the background."""
    uploaded = answered(
        client.post, "/api/v1/files/", files={"file": (name, b"%PDF-1.4\n", "application/pdf")}
    )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def settled(client, file_id: str, seconds: float) -> dict:
    """The stored file once processing completed or failed, or as it is after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        polled = answered(client.get, f"/api/v1/files/{file_id}/process/status")
        assert polled.status_code == 200, polled.text
        status = polled.json()
        if status.get("status") in ("completed", "failed"):
            break
        time.sleep(0.5)
    stored = answered(client.get, f"/api/v1/files/{file_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()["data"]


def conversion_limit(client) -> int | None:
    """The Docling API Timeout as Admin Settings > Documents loads it."""
    config = answered(client.get, RETRIEVAL_CONFIG[0])
    assert config.status_code == 200, config.text
    limit = config.json().get("DOCLING_API_TIMEOUT")
    return None if limit in (None, "") else int(limit)


def test_stuck_conversions_fail_at_the_limit_and_free_their_threads(docling, listener):
    client, _ = docling
    assert conversion_limit(client) == CONVERSION_LIMIT_SECONDS, (
        "DOCLING_API_TIMEOUT does not set the Docling API Timeout the admin settings show (#35625)"
    )
    serve_stuck_docling(listener)
    stuck = [
        upload(client, f"stuck-{index}-{uuid.uuid4().hex[:6]}.pdf") for index in range(THREADS)
    ]

    deadline = time.monotonic() + CONVERSION_LIMIT_SECONDS + 30
    for file_id in stuck:
        data = settled(client, file_id, deadline - time.monotonic())
        assert data.get("status") == "failed", f"a conversion never finished is {data} (#35625)"
        error = data.get("error") or ""
        assert f"timed out after {CONVERSION_LIMIT_SECONDS} seconds" in error, data

    serve_docling(listener, {"status": "success", "document": {"md_content": CONVERTED}})
    data = settled(client, upload(client, f"after-{uuid.uuid4().hex[:6]}.pdf"), 30)
    assert data.get("status") == "completed", f"the next upload after stuck ones is {data}"
    assert data.get("content") == CONVERTED


def test_the_admin_conversion_limit_is_saved_survives_a_restart_and_applies(
    docling, docling_instance, listener, admin
):
    client, _ = docling
    with admin.client() as default_client:
        assert conversion_limit(default_client) == DEFAULT_LIMIT_SECONDS, (
            "without DOCLING_API_TIMEOUT the Docling API Timeout is not five minutes (#35625)"
        )

    saved = answered(
        client.post, RETRIEVAL_CONFIG[1], json={"DOCLING_API_TIMEOUT": ADMIN_LIMIT_SECONDS}
    )
    assert saved.status_code == 200, saved.text
    assert saved.json().get("DOCLING_API_TIMEOUT") == ADMIN_LIMIT_SECONDS, (
        f"saving the Docling API Timeout gave {saved.json().get('DOCLING_API_TIMEOUT')!r} (#35625)"
    )
    assert conversion_limit(client) == ADMIN_LIMIT_SECONDS, (
        "the saved Docling API Timeout reads back"
    )

    docling_instance.restart()
    assert conversion_limit(client) == ADMIN_LIMIT_SECONDS, (
        "the Docling API Timeout saved in the admin settings is lost after a restart"
    )

    serve_stuck_docling(listener)
    started = time.monotonic()
    data = settled(client, upload(client, f"admin-{uuid.uuid4().hex[:6]}.pdf"), 30)
    waited = time.monotonic() - started

    assert data.get("status") == "failed", f"a conversion never finished is {data}"
    assert f"timed out after {ADMIN_LIMIT_SECONDS} seconds" in (data.get("error") or ""), data
    assert waited < CONVERSION_LIMIT_SECONDS, (
        f"the upload failed after {waited:.1f}s, not at the admin's {ADMIN_LIMIT_SECONDS}s limit"
    )


def test_a_poll_docling_never_answers_fails_the_upload(docling, listener):
    client, released = docling

    def never_answers(_request):
        released.wait(120)
        return json_answer({"task_id": STUCK_TASK, "task_status": "started"})

    listener.route("POST", CONVERT, json_answer({"task_id": STUCK_TASK, "task_status": "pending"}))
    listener.route("GET", f"/v1/status/poll/{STUCK_TASK}", never_answers)

    data = settled(client, upload(client, f"silent-{uuid.uuid4().hex[:6]}.pdf"), 50)

    assert data.get("status") == "failed", (
        f"an upload whose poll is never answered is {data} (#35625)"
    )
    assert "timed out" in (data.get("error") or "").lower(), data


def test_a_slow_conversion_inside_the_limit_still_converts(docling, listener):
    client, _ = docling
    task = "slow-task"
    started = time.monotonic()

    def finishes_after_three_seconds(_request):
        status = "started" if time.monotonic() - started < 3 else "success"
        return json_answer({"task_id": task, "task_status": status})

    listener.route("POST", CONVERT, json_answer({"task_id": task, "task_status": "pending"}))
    listener.route("GET", f"/v1/status/poll/{task}", finishes_after_three_seconds)
    listener.route(
        "GET",
        f"/v1/result/{task}",
        json_answer({"status": "success", "document": {"md_content": CONVERTED}}),
    )

    data = settled(client, upload(client, f"slow-{uuid.uuid4().hex[:6]}.pdf"), 30)

    assert data.get("status") == "completed", data
    assert data.get("content") == CONVERTED
    assert len(listener.requests_to(f"/v1/status/poll/{task}")) >= 2, (
        "the conversion was never polled"
    )
