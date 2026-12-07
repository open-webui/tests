"""API integration tests for /api/chat/completions.

These exercise the chat-completion entrypoint via httpx (no browser) and
target known regressions on the direct-API path (callers that pass no
chat_id, no session_id, etc., such as `curl` users and OpenAI-SDK clients).
"""

from __future__ import annotations

import uuid

import pytest

from harness import upstream as reply
from harness.upstream import MOCK_MODEL_ID


@pytest.mark.api
@pytest.mark.auth_required
@pytest.mark.regression
@pytest.mark.requires_source
def test_direct_chat_completion_no_chat_id_does_not_crash(make_user, upstream):
    """Regression for open-webui/open-webui#24553.

    Direct API calls to /api/chat/completions with no chat_id in the payload
    crashed in v0.9.5 with HTTP 400 ``'NoneType' object has no attribute
    'startswith'`` because the channels-streaming branch added to
    socket.main.get_event_emitter assumed chat_id was a string. The fix
    coalesces None to '' before the .startswith check.
    """
    prompt = f"ping {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("pong", match=reply.answering(prompt)))

    with make_user().client() as client:
        resp = client.post(
            "/api/chat/completions",
            json={
                "model": MOCK_MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
        )

    if resp.status_code == 400:
        try:
            detail = resp.json().get("detail", "")
        except ValueError:
            detail = resp.text
        assert "'NoneType' object has no attribute 'startswith'" not in detail, (
            f"Regression of #24553: {detail!r}"
        )

    assert resp.status_code == 200, (
        f"Direct chat completion without chat_id failed: HTTP {resp.status_code} {resp.text}"
    )
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "pong", body


@pytest.mark.api
@pytest.mark.auth_required
@pytest.mark.requires_source
def test_direct_chat_completion_returns_openai_shape(make_user, upstream):
    """Happy-path sanity: a minimal direct API call returns an OpenAI-shaped
    chat-completion object.
    """
    prompt = f"Reply with exactly: OK ({uuid.uuid4().hex[:8]})"
    upstream.queue(reply.text("OK", match=reply.answering(prompt)))

    with make_user().client() as client:
        resp = client.post(
            "/api/chat/completions",
            json={
                "model": MOCK_MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
        )

    assert resp.status_code == 200, (
        f"Direct chat completion failed: HTTP {resp.status_code} {resp.text}"
    )
    body = resp.json()
    assert body.get("object") == "chat.completion", body
    assert body.get("choices"), body
    message = body["choices"][0].get("message", {})
    assert message.get("role") == "assistant", body
    assert message.get("content") == "OK", body
