"""Regression: what the server reports about a request, in headers, the audit log and its log.

open-webui 0.11.0 fixes, each read where an operator reads it:

* `X-Process-Time` (#27368): the elapsed time was truncated with `int()`, so every sub-second
  response reported `0`.
* Pure-ASGI security headers (#26924, issue #26922): the configured security headers are
  stamped once on the response start, streamed replies included.
* Empty audit exclusion list (#27370, commit 2ef6c76): an emptied `AUDIT_EXCLUDED_PATHS` became
  `['']`, whose alternation matched every path and silently switched auditing off.
* Readable audit bodies (#27369): the audit middleware was registered after compression, so it
  sat outside it and recorded gzip bytes as the response.
* Blocked webhook targets (commit 0671b7a, issue #26975): the URL check shared a try block with
  the POST, so a blocked target logged a full traceback instead of one warning.
* Provider rejections (#27238, issues #27237/#26253): the reason, model and status of an upstream
  refusal never reached the server log.
* Feedback events (commit 300302d): the event read `feedback.rating`, an attribute the model does
  not have, so every feedback event said the rating was None.
* Values in error logs (commit 6aebfd8, #26814): loguru's `diagnose` was left at its default, so
  every logged traceback printed the local variables beside each frame, a user's chat message
  among them. `LOGURU_DIAGNOSE` now switches it on, off by default.
* Transcription chunk order (#27417, issue #27143): a recording over the 20 MB upload limit of
  speech-to-text engines is split into chunks, and their transcripts were joined in the order the
  engine finished them, not the order they were spoken. Splitting runs ffmpeg and ffprobe, so
  that test skips on a host without them.
* Licensed startup (commits 8f77533, 0c7ddbd): the lifespan fetched the license inline, so an
  instance with a `LICENSE_KEY` was not ready until the license server answered or timed out,
  and an unreachable license host raised out of the fetch instead of falling through to the next.
  The license hosts are fixed, so the instance reaches them through a local HTTPS proxy that
  refuses the first host and holds the connection to the second.

open-webui 0.12.4 journey (commit 52e155019): with `/chat` audited, every model call of a chat
request writes a `model_usage` audit entry with the model and its input, output and total tokens,
linked to the request's own entry by `request_id`. A tool call run writes one per round; a reply
that reports no usage writes none.

open-webui 0.13.5 journey (audit log options and details, #34663, #34664, #34665): a request with
no credential is skipped unless `ENABLE_AUDIT_ANONYMOUS_REQUESTS` is on; `AUDIT_INCLUDED_PATHS`
logs only its paths and ignores `AUDIT_EXCLUDED_PATHS`; every entry records its response status
even at `METADATA`; a sign-in or sign-up is logged under the account; the chat request's own entry
names its model; a background title task writes its model usage with `extra.task`; and with
`ENABLE_AUDIT_LOGS_FILE_STARTUP_CHECK` on, an audit log file that cannot be opened stops startup.
The filtering tests run on a second instance at `METADATA` with the same path both included and
excluded and anonymous auditing on.

Admin policy beside a page's own (ff3bdebb8, #36592): with `CONTENT_SECURITY_POLICY` set, a
skill file download kept only the admin's policy, which dropped its own sandbox. It now carries
both, and every other response carries the admin's policy once.

The header, audit and webhook tests run on an instance of their own, booted with security
headers, request-and-response auditing, an emptied exclusion list and a legacy `WEBHOOK_URL` on
loopback, which the webhook sender refuses.

Twin of unit/config/test_observability_middleware.py; the pure-ASGI audit of the middleware
stack stays there.

Discriminates: passes on bbfa876af; formatting the process time with `int()` fails the process
time test, reverting 2ef6c76 the audit tests, registering audit after compression the gzip test,
reverting 0671b7a the webhook test, dropping the rejection log line the provider tests, reading
`feedback.rating` again the feedback test, joining chunks with `asyncio.as_completed` the
transcription test, defaulting `LOGURU_DIAGNOSE` to true the traceback
test, fetching the license inline (or awaiting it without a timeout) the readiness test and
letting the first host's error escape the fetch the fall-through test. The header, GET, sign-in
and opted-in diagnose tests pass on both. The model usage tests pass on dev 948432b43; returning
early from `log_model_usage` fails the chat, tool call and API usage tests, dropping the usage
write after a tool call follow-up round fails the tool call test, and writing an entry for empty
usage fails the no-usage test. The 0.13.5 tests pass on dev 1c7d79a6e; auditing anonymous
requests always fails the default-off test and never the opt-in test, dropping the whitelist or
checking exclusions first fails the included-paths, opt-in and status tests, capturing the status
only at `REQUEST_RESPONSE` fails the status and sign-in tests, not keeping the signed-in user on
the request fails the sign-in and sign-up tests, a no-op `set_audit_model` fails the chat reply
test, dropping `extra.task` fails the title task test and swallowing the file error under the
check fails the startup test. The download policy test passes on dev 929085ab4 and fails with
the middleware part of ff3bdebb8 reverted (the download keeps only the admin's policy).
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx
import pytest

from harness import skill_files
from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.audio_engine import serve_audio_engine, using_audio_engine
from harness.chat import ask
from harness.instance import ADMIN_EMAIL, ADMIN_PASSWORD
from harness.listener import ReceivedRequest, json_answer
from harness.plugins import installed_function
from harness.prepared_data import BootOutcome, boot_until_settled, serving
from harness.python_tools import python_tool
from harness.skill_files import skill_md
from harness.upstream import MOCK_MODEL_ID

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

ADMIN_POLICY = "default-src 'self'; frame-ancestors 'none'"
OBSERVED = {
    "XFRAME_OPTIONS": "DENY",
    "CONTENT_SECURITY_POLICY": ADMIN_POLICY,
    "AUDIT_LOG_LEVEL": "REQUEST_RESPONSE",
    "AUDIT_EXCLUDED_PATHS": "",
    "WEBHOOK_URL": "http://127.0.0.1:9/hook",
}
WAIT_SECONDS = 10.0

FORWARD_FEEDBACK_EVENTS = """
import asyncio
import json
import urllib.request


class Event:
    async def event(self, event):
        if event["event"].startswith("feedback."):
            body = json.dumps(event).encode()
            headers = {{"Content-Type": "application/json"}}
            request = urllib.request.Request("{url}", data=body, headers=headers)
            response = await asyncio.to_thread(urllib.request.urlopen, request, timeout=10)
            response.close()
"""


@pytest.fixture
def observed(instance_with):
    return instance_with(OBSERVED)


def _eventually(read, timeout: float = WAIT_SECONDS):
    """The first truthy `read()` within the timeout, else its last value."""
    deadline = time.monotonic() + timeout
    value = read()
    while not value and time.monotonic() < deadline:
        time.sleep(0.1)
        value = read()
    return value


def _audit_entries(instance, path_suffix: str) -> list[dict]:
    audit_log = instance.data_dir / "audit.log"
    if not audit_log.exists():
        return []
    entries = [json.loads(line) for line in audit_log.read_text().splitlines() if line.strip()]
    return [entry for entry in entries if entry["request_uri"].split("?")[0].endswith(path_suffix)]


def _create_note(client, title: str, words: int = 20, **options):
    return client.post(
        "/api/v1/notes/create",
        json={"title": title, "data": {"content": {"md": "lorem ipsum " * words}}},
        **options,
    )


# response headers


def test_a_fast_response_reports_its_fractional_process_time(user):
    with user.client() as client:
        response = client.get("/api/config")

    reported = response.headers.get_list("x-process-time")
    assert len(reported) == 1, reported
    assert 0 < float(reported[0]) < 30, (
        f"a sub-second response reported X-Process-Time {reported[0]!r}; int() truncation "
        "reports 0 for every one of them (#27368)"
    )


def test_a_streamed_reply_arrives_whole_with_each_header_once(observed):
    pieces = [f"piece-{index} " for index in range(20)]
    prompt = f"stream to me {uuid.uuid4().hex[:8]}"
    observed.upstream.queue(reply.text(pieces, match=reply.answering(prompt)))
    request = {
        "model": MOCK_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }

    with admin_of(observed).client() as client:
        with client.stream("POST", "/api/chat/completions", json=request) as response:
            body = "".join(response.iter_text())

    assert response.headers.get_list("x-frame-options") == ["DENY"]
    assert response.headers.get_list("content-security-policy") == [ADMIN_POLICY]
    assert len(response.headers.get_list("x-process-time")) == 1
    assert all(piece.strip() in body for piece in pieces), body
    assert "[DONE]" in body


def test_a_download_keeps_its_own_policy_beside_the_admins(observed):
    page = "<html><body><script>document.title = 'ran'</script></body></html>"
    skill = skill_files.create(
        admin_of(observed), {"SKILL.md": skill_md("Harbour", "Read the page."), "page.html": page}
    )

    with admin_of(observed).client() as client:
        download = client.get(
            f"/api/v1/skills/id/{skill['id']}/files/content",
            params={"version_id": skill["version_id"], "path": "page.html"},
        )
        ordinary = client.get("/api/config")

    assert download.status_code == 200 and download.text == page, download.text
    policies = download.headers.get_list("content-security-policy")
    assert ADMIN_POLICY in policies, f"the admin's policy is missing on a download: {policies}"
    assert any("sandbox" in policy.split() for policy in policies), (
        f"the admin's policy replaced the download's own sandbox: {policies}"
    )
    assert ordinary.headers.get_list("content-security-policy") == [ADMIN_POLICY], (
        f"an ordinary response carries {ordinary.headers.get_list('content-security-policy')}"
    )


# audit log


def test_an_emptied_exclusion_list_still_audits_every_path(observed):
    title = f"audited-{uuid.uuid4().hex[:8]}"
    with admin_of(observed).client() as client:
        created = _create_note(client, title)
    assert created.status_code == 200, created.text

    audited = _eventually(
        lambda: [
            entry
            for entry in _audit_entries(observed, "/notes/create")
            if title in entry["request_object"]
        ]
    )
    assert audited, (
        "an emptied AUDIT_EXCLUDED_PATHS switched auditing off, because the empty entry "
        "matched every path (#27370)"
    )
    assert audited[0]["verb"] == "POST"
    assert audited[0]["user"]["email"] == ADMIN_EMAIL


def test_a_compressed_response_is_recorded_readable(observed):
    title = f"compressed-{uuid.uuid4().hex[:8]}"
    with admin_of(observed).client() as client:
        # between the compression threshold and the audit body cap, so it is both
        created = _create_note(client, title, words=30, headers={"Accept-Encoding": "gzip"})
    assert created.status_code == 200, created.text
    assert created.headers.get("content-encoding") == "gzip", "the response was not compressed"

    audited = _eventually(
        lambda: [
            entry
            for entry in _audit_entries(observed, "/notes/create")
            if title in entry["request_object"]
        ]
    )
    assert audited, "the request was never audited"
    recorded = audited[0]["response_object"]
    assert title in recorded, (
        "the audit log recorded the compressed bytes, not the response, because auditing sat "
        f"outside compression (#27369): {recorded[:120]!r}"
    )
    assert json.loads(recorded)["title"] == title


def test_a_get_is_not_audited_and_a_sign_in_is(observed):
    with admin_of(observed).client() as client:
        client.get("/api/v1/notes/").raise_for_status()
        signed_in = client.post(
            "/api/v1/auths/signin", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}
        )
    assert signed_in.status_code == 200, signed_in.text

    sign_ins = _eventually(lambda: _audit_entries(observed, "/auths/signin"))
    assert sign_ins, "a sign-in was not audited"
    assert ADMIN_PASSWORD not in sign_ins[-1]["request_object"]
    assert _audit_entries(observed, "/api/v1/notes/") == []


def _signed_out_client(instance) -> httpx.Client:
    return httpx.Client(base_url=instance.base_url, timeout=120.0)


def _entries_marked(instance, path_suffix: str, marker: str) -> list[dict]:
    return [
        entry for entry in _audit_entries(instance, path_suffix) if marker in entry["request_uri"]
    ]


def test_a_sign_in_is_logged_under_the_account_that_signed_in(observed):
    account = create_user(observed)
    marker = uuid.uuid4().hex

    with _signed_out_client(observed) as client:
        signed_in = client.post(
            f"/api/v1/auths/signin?probe={marker}",
            json={"email": account.email, "password": account.password},
        )
    assert signed_in.status_code == 200, signed_in.text

    entries = _eventually(lambda: _entries_marked(observed, "/auths/signin", marker))
    assert len(entries) == 1, f"the sign-in was audited {len(entries)} times: {entries}"
    assert entries[0]["user"].get("email") == account.email, (
        f"a successful sign-in was logged without naming the account: {entries[0]['user']}"
    )
    assert entries[0]["response_status_code"] == 200, entries[0]


def test_a_sign_up_is_logged_under_the_new_account(observed, preserve):
    preserve("admin_config", on=observed)
    with admin_of(observed).client() as client:
        config_response = client.get("/api/v1/auths/admin/config")
        assert config_response.status_code == 200, config_response.text
        opened = client.post(
            "/api/v1/auths/admin/config", json={**config_response.json(), "ENABLE_SIGNUP": True}
        )
    assert opened.status_code == 200, opened.text
    marker = uuid.uuid4().hex
    email = f"signup-{marker[:12]}@example.com"

    with _signed_out_client(observed) as client:
        signed_up = client.post(
            f"/api/v1/auths/signup?probe={marker}",
            json={"name": "New Account", "email": email, "password": "signup-password-1"},
        )
    assert signed_up.status_code == 200, signed_up.text

    entries = _eventually(lambda: _entries_marked(observed, "/auths/signup", marker))
    assert len(entries) == 1, f"the sign-up was audited {len(entries)} times: {entries}"
    assert entries[0]["user"].get("email") == email, (
        f"a successful sign-up was logged without naming the new account: {entries[0]['user']}"
    )


def test_a_signed_out_request_is_not_logged_by_default(observed):
    marker = uuid.uuid4().hex
    with _signed_out_client(observed) as client:
        refused = _create_note(client, "anonymous", params={"probe": marker})
    assert refused.status_code == 401, refused.text
    with admin_of(observed).client() as client:
        created = _create_note(client, "signed in", params={"probe": marker})
    assert created.status_code == 200, created.text

    signed_in_entries = _eventually(lambda: _entries_marked(observed, "/notes/create", marker))
    assert signed_in_entries, "the signed-in request with the same path was never audited"
    anonymous = [entry for entry in signed_in_entries if not entry["user"]]
    assert anonymous == [], (
        "a request with no credential was audited although ENABLE_AUDIT_ANONYMOUS_REQUESTS is off: "
        f"{anonymous}"
    )


# AUDIT_INCLUDED_PATHS with an exclusion of the same path, anonymous requests and the lowest level

FILTERED = {
    "AUDIT_LOG_LEVEL": "METADATA",
    "AUDIT_INCLUDED_PATHS": "/notes",
    "AUDIT_EXCLUDED_PATHS": "/notes",
    "ENABLE_AUDIT_ANONYMOUS_REQUESTS": "true",
}


@pytest.fixture
def filtered(instance_with):
    return instance_with(FILTERED)


def test_only_included_paths_are_logged_and_their_exclusion_is_ignored(filtered):
    marker = uuid.uuid4().hex
    with admin_of(filtered).client() as client:
        note = _create_note(client, "included", params={"probe": marker})
        folder = client.post(
            "/api/v1/folders/", params={"probe": marker}, json={"name": f"folder-{marker[:8]}"}
        )
    assert note.status_code == 200, note.text
    assert folder.status_code == 200, folder.text

    notes = _eventually(lambda: _entries_marked(filtered, "/notes/create", marker))
    assert len(notes) == 1, (
        "a path listed in AUDIT_INCLUDED_PATHS was not logged once although AUDIT_EXCLUDED_PATHS, "
        f"which should be ignored then, lists it too: {notes}"
    )
    assert notes[0]["user"]["email"] == ADMIN_EMAIL
    folders = [
        entry for entry in _audit_entries(filtered, "/folders/") if marker in entry["request_uri"]
    ]
    assert folders == [], f"a path missing from AUDIT_INCLUDED_PATHS was logged: {folders}"


def _boot_with_unopenable_audit_log(data_dir: Path, startup_check: bool) -> BootOutcome:
    data_dir.mkdir()
    # a file where the audit log's folder should be
    (data_dir / "blocked").write_text("not a folder")
    settings = {
        "AUDIT_LOG_LEVEL": "METADATA",
        "ENABLE_AUDIT_LOGS_FILE": "true",
        "AUDIT_LOGS_FILE_PATH": str(data_dir / "blocked" / "audit.log"),
        "ENABLE_AUDIT_LOGS_FILE_STARTUP_CHECK": "true" if startup_check else "false",
    }
    return boot_until_settled(data_dir, settings=settings)


def test_an_unopenable_audit_log_stops_startup_only_with_the_check_on(tmp_path):
    checked = _boot_with_unopenable_audit_log(tmp_path / "checked", startup_check=True)
    unchecked = _boot_with_unopenable_audit_log(tmp_path / "unchecked", startup_check=False)

    assert not checked.healthy and checked.exit_code not in (None, 0), (
        "with ENABLE_AUDIT_LOGS_FILE_STARTUP_CHECK on, an audit log that cannot be opened did "
        f"not stop startup (healthy={checked.healthy}, exit={checked.exit_code}):\n"
        f"{checked.log[-2000:]}"
    )
    assert unchecked.healthy, (
        "with the startup check off, an audit log that cannot be opened stopped startup:\n"
        f"{unchecked.log[-2000:]}"
    )


def test_a_signed_out_request_is_logged_when_anonymous_auditing_is_on(filtered):
    marker = uuid.uuid4().hex
    with _signed_out_client(filtered) as client:
        refused = _create_note(client, "anonymous", params={"probe": marker})
    assert refused.status_code == 401, refused.text

    entries = _eventually(lambda: _entries_marked(filtered, "/notes/create", marker))
    assert len(entries) == 1, (
        f"with ENABLE_AUDIT_ANONYMOUS_REQUESTS on a signed-out request was logged {len(entries)} "
        f"times: {entries}"
    )
    assert not entries[0]["user"], f"a signed-out request was logged under a user: {entries[0]}"
    assert entries[0]["verb"] == "POST"


def test_every_entry_records_success_or_failure_at_the_metadata_level(filtered):
    marker = uuid.uuid4().hex
    with admin_of(filtered).client() as client:
        created = _create_note(client, "succeeds", params={"probe": marker})
        missing = client.post(
            f"/api/v1/notes/{uuid.uuid4()}/update",
            params={"probe": marker},
            json={"title": "gone", "data": {"content": {"md": "gone"}}},
        )
    assert created.status_code == 200, created.text
    assert missing.status_code >= 400, missing.text

    succeeded = _eventually(lambda: _entries_marked(filtered, "/notes/create", marker))
    failed = _eventually(lambda: _entries_marked(filtered, "/update", marker))
    assert len(succeeded) == 1 and len(failed) == 1, (succeeded, failed)
    assert succeeded[0]["response_status_code"] == 200, (
        f"at AUDIT_LOG_LEVEL=METADATA a successful request did not record its outcome: {succeeded}"
    )
    assert failed[0]["response_status_code"] == missing.status_code, (
        f"at AUDIT_LOG_LEVEL=METADATA a failed request did not record its outcome: {failed}"
    )


# model usage in the audit log

ADD_TOOL = '''
class Tools:
    async def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b
'''


def _tokens(prompt: int, completion: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _audited_chat_request(instance, prompt: str) -> dict:
    """The HTTP audit entry of the chat request that carried `prompt`."""
    entries = _eventually(
        lambda: [
            entry
            for entry in _audit_entries(instance, "/api/chat/completions")
            if entry["extra"].get("event") != "model_usage" and prompt in entry["request_object"]
        ]
    )
    assert len(entries) == 1, f"the chat request was audited {len(entries)} times: {entries}"
    return entries[0]


def _model_usage_entries(instance, request_id: str) -> list[dict]:
    return [
        entry
        for entry in _audit_entries(instance, "/api/chat/completions")
        if entry["extra"].get("event") == "model_usage"
        and entry["extra"].get("request_id") == request_id
    ]


def _usage_of(prompt: int, completion: int) -> dict:
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
    }


def test_a_chat_reply_writes_its_model_usage_linked_to_the_request(observed):
    prompt = f"count my tokens {uuid.uuid4().hex[:8]}"
    observed.upstream.queue(
        reply.text("counted", usage=_tokens(11, 7), match=reply.answering(prompt))
    )

    with admin_of(observed).client() as client:
        ask(client, prompt)
    request = _audited_chat_request(observed, prompt)
    usages = _eventually(lambda: _model_usage_entries(observed, request["id"]))

    assert len(usages) == 1, (
        f"a reply with usage wrote {len(usages)} model usage entries for its request, not one"
    )
    assert usages[0]["model_id"] == MOCK_MODEL_ID, usages[0]
    assert usages[0]["usage"] == _usage_of(11, 7), (
        f"the model usage entry did not carry the reply's token counts: {usages[0]['usage']}"
    )
    assert usages[0]["id"] != request["id"]
    assert usages[0]["user"]["email"] == ADMIN_EMAIL
    assert request["model_id"] == MOCK_MODEL_ID, (
        f"the chat request's entry did not record its model: {request['model_id']!r}"
    )


def _is_task(body: dict) -> bool:
    return not body.get("stream")


def test_a_background_title_task_writes_model_usage_naming_its_task(observed, preserve):
    preserve("tasks", on=observed)
    owner = admin_of(observed)
    with owner.client() as client:
        tasks_response = client.get("/api/v1/system_model/config")
        assert tasks_response.status_code == 200, tasks_response.text
        enabled = client.post(
            "/api/v1/system_model/config/update",
            json={**tasks_response.json(), "ENABLE_TITLE_GENERATION": True},
        )
    assert enabled.status_code == 200, enabled.text
    prompt = f"title me {uuid.uuid4().hex[:8]}"
    observed.upstream.queue(
        reply.text('{"title": "Audited title"}', usage=_tokens(9, 3), match=_is_task),
        reply.text("answered", usage=_tokens(11, 7), match=reply.answering(prompt)),
    )

    with owner.client() as client:
        ask(client, prompt, background_tasks={"title_generation": True})
    request = _audited_chat_request(observed, prompt)
    _eventually(lambda: len(_model_usage_entries(observed, request["id"])) >= 2)
    usages = _model_usage_entries(observed, request["id"])

    titled = [entry for entry in usages if entry["extra"].get("task") == "title_generation"]
    assert len(titled) == 1, (
        f"the title task's model usage was not logged once under its task name: {usages}"
    )
    assert titled[0]["model_id"] == MOCK_MODEL_ID, titled[0]
    assert titled[0]["usage"] == _usage_of(9, 3), titled[0]["usage"]
    replies = [entry for entry in usages if "task" not in entry["extra"]]
    assert [entry["usage"] for entry in replies] == [_usage_of(11, 7)], (
        f"the chat reply's own model usage was missing or named a task: {usages}"
    )


def test_each_tool_call_round_writes_its_own_model_usage(observed):
    prompt = f"add two and three {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    owner = admin_of(observed)

    with python_tool(owner, ADD_TOOL, name="Adder") as tool_id, owner.client() as client:
        observed.upstream.queue(
            reply.tool_call("add", {"a": 2, "b": 3}, usage=_tokens(20, 5), match=answering),
            reply.text("five", usage=_tokens(30, 2), match=answering),
        )
        _, message = ask(client, prompt, tool_ids=[tool_id])
    assert message["content"] == "five", message
    request = _audited_chat_request(observed, prompt)
    _eventually(lambda: len(_model_usage_entries(observed, request["id"])) >= 2)
    usages = _model_usage_entries(observed, request["id"])

    assert [entry["usage"] for entry in usages] == [_usage_of(20, 5), _usage_of(30, 2)], (
        "a tool call run did not write one model usage entry per round with that round's "
        f"tokens: {usages}"
    )
    assert all(entry["model_id"] == MOCK_MODEL_ID for entry in usages), usages


def test_a_reply_without_usage_writes_no_model_usage(observed):
    prompt = f"no counts here {uuid.uuid4().hex[:8]}"
    observed.upstream.queue(reply.text("uncounted", match=reply.answering(prompt)))

    with admin_of(observed).client() as client:
        _, message = ask(client, prompt)
    assert message["content"] == "uncounted", message
    request = _audited_chat_request(observed, prompt)
    # nothing more is expected; the pause gives a late entry time to land
    time.sleep(1)

    assert _model_usage_entries(observed, request["id"]) == [], (
        "a reply that reported no usage still wrote a model usage entry"
    )


@pytest.mark.parametrize("stream", [True, False])
def test_an_api_completion_writes_its_model_usage(observed, stream):
    prompt = f"api tokens {uuid.uuid4().hex[:8]}"
    observed.upstream.queue(
        reply.text("counted", usage=_tokens(13, 4), match=reply.answering(prompt))
    )
    request = {
        "model": MOCK_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    }

    with admin_of(observed).client() as client:
        answered = client.post("/api/chat/completions", json=request)
    assert answered.status_code == 200, answered.text
    audited = _audited_chat_request(observed, prompt)
    usages = _eventually(lambda: _model_usage_entries(observed, audited["id"]))

    assert [entry["usage"] for entry in usages] == [_usage_of(13, 4)], (
        f"an API completion (stream={stream}) did not write its model usage once: {usages}"
    )
    assert usages[0]["model_id"] == MOCK_MODEL_ID, usages[0]


# server log


def test_a_blocked_webhook_target_logs_one_warning_without_a_traceback(observed):
    offset = observed.log_size()
    create_user(observed)

    _eventually(
        lambda: any(mark in observed.log_since(offset) for mark in ("Webhook skipped", "Traceback"))
    )
    logged = observed.log_since(offset)
    assert "Traceback" not in logged, (
        "a blocked webhook target logged a full traceback instead of one warning (#26975):\n"
        f"{logged[-2000:]}"
    )
    assert "Webhook skipped" in logged, f"the blocked webhook was never reported:\n{logged[-2000:]}"


@pytest.mark.parametrize("status, level", [(400, "WARNING"), (429, "WARNING"), (503, "ERROR")])
def test_a_provider_rejection_reaches_the_server_log(instance, make_user, upstream, status, level):
    reason = f"max_tokens is too large ({uuid.uuid4().hex[:6]})"
    prompt = f"hello {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.error(status, reason, match=reply.answering(prompt)))
    offset = instance.log_size()

    with make_user().client() as client:
        ask(client, prompt)

    lines = _eventually(
        lambda: [line for line in instance.log_since(offset).splitlines() if reason in line]
    )
    assert lines, (
        f"the provider's HTTP {status} reason never reached the server log (#27238):\n"
        f"{instance.log_since(offset)[-2000:]}"
    )
    assert f"HTTP {status}" in lines[0] and MOCK_MODEL_ID in lines[0]
    assert f"| {level}" in lines[0], lines[0]


# events


def _feedback_events(listener, event_name: str) -> list[dict]:
    received = [request.json() for request in listener.requests_to("/events")]
    return [event for event in received if event["event"] == event_name]


def test_feedback_events_carry_the_rating(admin, make_user, listener):
    listener.route("POST", "/events", json_answer({}))
    source = FORWARD_FEEDBACK_EVENTS.format(url=f"{listener.base_url}/events")

    with installed_function(admin, source), make_user().client() as client:
        created = client.post(
            "/api/v1/evaluations/feedback",
            json={"type": "rating", "data": {"rating": 1, "model_id": MOCK_MODEL_ID}},
        )
        assert created.status_code == 200, created.text
        feedback_id = created.json()["id"]
        created_events = _eventually(lambda: _feedback_events(listener, "feedback.created"))

        updated = client.post(
            f"/api/v1/evaluations/feedback/{feedback_id}",
            json={"type": "rating", "data": {"rating": -1, "model_id": MOCK_MODEL_ID}},
        )
        assert updated.status_code == 200, updated.text
        updated_events = _eventually(lambda: _feedback_events(listener, "feedback.updated"))

    assert created_events, "no feedback.created event reached the event function"
    assert created_events[0]["data"]["rating"] == 1, (
        "the feedback event reported no rating, because it read an attribute the feedback "
        f"model does not have: {created_events[0]['data']}"
    )
    assert updated_events and updated_events[0]["data"]["rating"] == -1, updated_events


# tracebacks in the server log

# Short enough to fall inside loguru's truncated rendering of the chat body.
PRIVATE_MESSAGE = "pw hunter2"

FAILING_OUTLET = """
class Filter:
    async def outlet(self, body):
        raise RuntimeError("the outlet filter broke")
"""


def _outlet_failure_log(target, admin) -> str:
    offset = target.log_size()
    with installed_function(admin, FAILING_OUTLET, is_global=True), admin.client() as client:
        ask(client, PRIVATE_MESSAGE)
        _eventually(lambda: "the outlet filter broke" in target.log_since(offset))
    logged = target.log_since(offset)
    assert "Traceback" in logged, f"the failing filter logged no traceback:\n{logged[-2000:]}"
    return logged


def test_a_logged_traceback_does_not_print_the_users_message(instance, admin, upstream):
    logged = _outlet_failure_log(instance, admin)

    assert PRIVATE_MESSAGE not in logged, (
        "a logged traceback printed the local variables beside its frames, the user's chat "
        f"message among them (#26814):\n{logged[-3000:]}"
    )


def test_an_operator_who_opts_in_sees_the_values(instance_with):
    diagnosing = instance_with({"LOGURU_DIAGNOSE": "true"})

    logged = _outlet_failure_log(diagnosing, admin_of(diagnosing))

    assert PRIVATE_MESSAGE in logged, (
        "with LOGURU_DIAGNOSE=true the traceback no longer shows the chat body beside its frame; "
        "retarget the probe message, the test above proves nothing without this"
    )


# transcription of a long recording

# 32 kbit/s for 93 minutes is still over 20 MB after the server's own compression.
LONG_RECORDING_SECONDS = 5600


@pytest.fixture(scope="module")
def long_recording(tmp_path_factory) -> Path:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("splitting a long recording needs ffmpeg and ffprobe on PATH")
    recording = tmp_path_factory.mktemp("recording") / "meeting.mp3"
    tone = f"sine=frequency=440:sample_rate=16000:duration={LONG_RECORDING_SECONDS}"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", tone]
        + ["-ac", "1", "-b:a", "32k", str(recording)],
        check=True,
        timeout=300,
    )
    return recording


def _chunk_index(request: ReceivedRequest) -> int:
    match = re.search(rb'filename="[^"]*_chunk_(\d+)\.', request.body)
    assert match, f"the chunk upload named no chunk: {request.body[:300]!r}"
    return int(match.group(1))


def test_a_long_recording_is_transcribed_in_spoken_order(
    admin, make_user, listener, long_recording
):
    engine = serve_audio_engine(listener)
    later_chunks_done = threading.Event()

    def later_chunks_answer_first(request: ReceivedRequest):
        index = _chunk_index(request)
        if index == 0:
            later_chunks_done.wait(timeout=60)
        else:
            later_chunks_done.set()
        return json_answer({"text": f"part{index}"})

    listener.route("POST", "/audio/transcriptions", later_chunks_answer_first)
    with admin.client() as admin_client, using_audio_engine(admin_client, engine):
        with make_user().client() as client, long_recording.open("rb") as audio:
            transcribed = client.post(
                "/api/v1/audio/transcriptions",
                files={"file": ("meeting.mp3", audio, "audio/mpeg")},
                timeout=600,
            )

    assert transcribed.status_code == 200, transcribed.text
    chunks = len(engine.transcription_requests())
    assert chunks > 1, "the recording was not split; lengthen it past the upload limit"
    spoken_order = " ".join(f"part{index}" for index in range(chunks))
    assert transcribed.json()["text"] == spoken_order, (
        "the chunks were joined in the order the engine finished them, not the order they were "
        f"spoken (#27143): {transcribed.json()['text']!r}"
    )


def test_a_chunk_the_engine_fails_fails_the_whole_transcription(
    admin, make_user, listener, long_recording
):
    engine = serve_audio_engine(listener)

    def the_last_chunk_fails(request: ReceivedRequest):
        if _chunk_index(request) == 0:
            return json_answer({"text": "part0"})
        return json_answer({"error": {"message": "the engine is overloaded"}}, status=500)

    listener.route("POST", "/audio/transcriptions", the_last_chunk_fails)
    with admin.client() as admin_client, using_audio_engine(admin_client, engine):
        with make_user().client() as client, long_recording.open("rb") as audio:
            transcribed = client.post(
                "/api/v1/audio/transcriptions",
                files={"file": ("meeting.mp3", audio, "audio/mpeg")},
                timeout=600,
            )

    assert len(engine.transcription_requests()) > 1
    assert transcribed.status_code >= 400, (
        f"a chunk the engine refused still produced a transcript: {transcribed.text}"
    )
    assert "part0" not in transcribed.text


# licensed startup

REFUSED_LICENSE_HOST = "api.openwebui.com:443"
HELD_LICENSE_HOST = "licenses.api.openwebui.com:443"


class LicenseProxy:
    """An HTTPS proxy: refuses CONNECT to the first license host, holds the second one open."""

    def __init__(self) -> None:
        self.server = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.server.getsockname()[1]}"
        self.targets: list[str] = []
        self.open_targets: list[str] = []
        self.lock = threading.Lock()

    def serve(self) -> None:
        while True:
            try:
                connection, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(connection,), daemon=True).start()

    def _handle(self, connection: socket.socket) -> None:
        with connection:
            request = b""
            while b"\r\n\r\n" not in request:
                received = connection.recv(4096)
                if not received:
                    return
                request += received
            target = request.split(b" ")[1].decode()
            with self.lock:
                self.targets.append(target)
            if target == REFUSED_LICENSE_HOST:
                connection.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                return
            with self.lock:
                self.open_targets.append(target)
            try:
                while connection.recv(4096):
                    pass
            except OSError:
                pass
            with self.lock:
                self.open_targets.remove(target)

    def pending(self) -> list[str]:
        with self.lock:
            return list(self.open_targets)


@contextmanager
def license_proxy() -> Iterator[LicenseProxy]:
    proxy = LicenseProxy()
    threading.Thread(target=proxy.serve, daemon=True).start()
    try:
        yield proxy
    finally:
        proxy.server.close()


@pytest.fixture(scope="module")
def licensed_boot(tmp_path_factory) -> dict:
    """What the license proxy saw by the time a licensed instance first answered `/health`."""
    with license_proxy() as proxy:
        env = {
            "LICENSE_KEY": "test-license-key",
            "HTTPS_PROXY": proxy.url,
            "https_proxy": proxy.url,
            "NO_PROXY": "127.0.0.1,localhost",
        }
        with serving(tmp_path_factory.mktemp("licensed"), env) as backend:
            ready = {"pending": proxy.pending(), "targets": list(proxy.targets)}
            ready["log"] = backend.log()
    return ready


def test_startup_does_not_wait_on_the_license_server(licensed_boot):
    assert licensed_boot["pending"] == [HELD_LICENSE_HOST], (
        "the instance only became ready once the license request had ended, so startup waits "
        f"on the license server; proxy saw {licensed_boot['targets']}"
    )


def test_an_unreachable_license_host_falls_through_to_the_next(licensed_boot):
    assert licensed_boot["targets"][:2] == [REFUSED_LICENSE_HOST, HELD_LICENSE_HOST], (
        "the refused first license host ended the lookup instead of falling through to the "
        f"second: {licensed_boot['targets']}\n{licensed_boot['log'][-2000:]}"
    )
