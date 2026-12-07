"""Journey: the task routes run only on a model the caller may read, and only admins configure them.

Title, follow-up, tag, image prompt, query, autocompletion, emoji and mixture-of-agents
generation each take the chat's model and call it. A user naming a provider model with no
workspace entry, or one whose entry is shared with nobody, is refused and the provider never
sees the task; once the entry is shared with them the same request is answered by that model.
The same access check holds when an admin points a per-task model override at a model the
caller cannot read. Saving the task settings is refused to a user and leaves them as they were.
Since 0.13.1 (#33857) autocompletion while a coding agent is the chat's model
(`agent:<terminal>:<agent>:<model>`, a model the instance does not list) runs on the admin's
task model, and with no task model it is skipped with a 200 and no completion, where it used to
fail with "Model not found".

Discriminates: in a backend copy, skipping the model check both in `generate_chat_completion`
of `utils/chat.py` and in the OpenAI route it hands the task to (`bypass_filter` forced on)
turns all refusal rows red (the provider runs the task for the user); either one alone stays
green, as the other still refuses. Switching `update_task_config` to `get_verified_user` turns
the settings test red. The agent autocompletion tests pass on dev e8c0ad85e and fail on
e1aa2e30f^ in a backend copy (both answer 404). The per-task override access test passes on
dev 9b97a5ae8 and fails on 9b97a5ae8^ (ignores `TITLE_GENERATION_MODEL` and runs on `mock-model`).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

TASK_CONFIG = ("/api/v1/system_model/config", "/api/v1/system_model/config/update")
TASKS_ON = {
    "ENABLE_TITLE_GENERATION": True,
    "ENABLE_FOLLOW_UP_GENERATION": True,
    "ENABLE_TAGS_GENERATION": True,
    "ENABLE_SEARCH_QUERY_GENERATION": True,
    "ENABLE_AUTOCOMPLETE_GENERATION": True,
}
MESSAGES = [
    {"role": "user", "content": "how do herons fish?"},
    {"role": "assistant", "content": "They stand still and strike."},
]

# task: (path, body without the model)
TASKS = {
    "title": ("/api/v1/system_model/title/completions", {"messages": MESSAGES}),
    "follow-up": ("/api/v1/system_model/follow_up/completions", {"messages": MESSAGES}),
    "tags": ("/api/v1/system_model/tags/completions", {"messages": MESSAGES}),
    "image prompt": ("/api/v1/system_model/image_prompt/completions", {"messages": MESSAGES}),
    "search queries": (
        "/api/v1/system_model/queries/completions",
        {"type": "web_search", "messages": MESSAGES},
    ),
    "autocompletion": (
        "/api/v1/system_model/auto/completions",
        {"type": "general", "prompt": "herons", "messages": MESSAGES},
    ),
    "emoji": ("/api/v1/system_model/emoji/completions", {"prompt": "herons fishing"}),
    "mixture of agents": (
        "/api/v1/system_model/moa/completions",
        {"prompt": "how do herons fish?", "responses": ["they wait", "they strike"]},
    ),
}


@pytest.fixture
def tasks_on(admin, preserve, upstream) -> Iterator[str]:
    """Every gated task switched on, with a provider model only the admin can use so far."""
    preserve("tasks")
    gated_model = f"task-gated-{uuid.uuid4().hex[:8]}"
    upstream.models.append(gated_model)
    try:
        with admin.client() as client:
            current = client.get(TASK_CONFIG[0])
            assert current.status_code == 200, current.text
            client.post(TASK_CONFIG[1], json={**current.json(), **TASKS_ON}).raise_for_status()
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        yield gated_model
    finally:
        if gated_model in upstream.models:
            upstream.models.remove(gated_model)
        with admin.client() as client:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()


@contextlib.contextmanager
def _workspace_entry(admin, model_id: str, access_grants: list[dict]) -> Iterator[None]:
    form = {
        "id": model_id,
        "base_model_id": None,
        "name": model_id,
        "meta": {},
        "params": {},
        "access_grants": access_grants,
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        try:
            yield
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def _run_task(actor, task: str, model_id: str):
    path, body = TASKS[task]
    with actor.client() as client:
        return client.post(path, json={**body, "model": model_id})


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("entry", ["unregistered", "unshared"])
def test_a_task_on_a_model_the_user_cannot_read_is_refused(
    task, entry, tasks_on, admin, make_user, upstream
):
    gated_model = tasks_on
    with contextlib.ExitStack() as stack:
        if entry == "unshared":
            stack.enter_context(_workspace_entry(admin, gated_model, []))
        answered = _run_task(make_user(), task, gated_model)

    assert answered.status_code >= 400, (
        f"a user ran {task} generation on the {entry} {gated_model}: {answered.text[:200]}"
    )
    assert [body for body in upstream.chat_requests() if body.get("model") == gated_model] == []


@pytest.mark.parametrize("task", TASKS)
def test_a_task_on_a_model_shared_with_the_user_runs(task, tasks_on, admin, make_user, upstream):
    gated_model = tasks_on
    reader = make_user()
    upstream.queue(
        reply.text(
            '{"title": "Heron fishing"}', match=lambda body: body.get("model") == gated_model
        )
    )
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with _workspace_entry(admin, gated_model, [grant]):
        answered = _run_task(reader, task, gated_model)

    assert answered.status_code == 200, answered.text
    models = [
        body["model"] for body in upstream.chat_requests() if body.get("model") == gated_model
    ]
    assert models == [gated_model], f"expected one call to {gated_model}, got {models}"


def test_a_user_cannot_change_the_task_settings(admin, make_user, preserve):
    preserve("tasks")
    with admin.client() as client:
        read_before = client.get(TASK_CONFIG[0])
        assert read_before.status_code == 200, read_before.text
        before = read_before.json()
    changed = {**before, "ENABLE_TITLE_GENERATION": not before["ENABLE_TITLE_GENERATION"]}

    with make_user().client() as client:
        refused = client.post(TASK_CONFIG[1], json=changed)
    with admin.client() as client:
        read_after = client.get(TASK_CONFIG[0])
        assert read_after.status_code == 200, read_after.text
        after = read_after.json()

    assert refused.status_code == 401, refused.text
    assert after == before


AGENT_MODEL = "agent:harbour-terminal:opencode:big-model"


def _autocomplete_for_an_agent_chat(actor):
    path, body = TASKS["autocompletion"]
    with actor.client() as client:
        return client.post(path, json={**body, "model": AGENT_MODEL})


def test_autocompletion_in_an_agent_chat_runs_on_the_task_model(
    tasks_on, admin, make_user, upstream
):
    with admin.client() as client:
        read = client.get(TASK_CONFIG[0])
        assert read.status_code == 200, read.text
        saved = client.post(
            TASK_CONFIG[1], json={**read.json(), "SYSTEM_MODEL_EXTERNAL": "mock-model"}
        )
    assert saved.status_code == 200, saved.text
    answering = reply.answering("herons")
    upstream.queue(reply.text('{"text": " stand still"}', match=answering))

    answered = _autocomplete_for_an_agent_chat(make_user())

    assert answered.status_code == 200, f"autocompletion in an agent chat failed: {answered.text}"
    models = [body["model"] for body in upstream.chat_requests() if answering(body)]
    assert models == ["mock-model"], f"autocompletion ran on {models}"


def test_autocompletion_in_an_agent_chat_without_a_task_model_is_skipped(
    tasks_on, admin, make_user, upstream
):
    with admin.client() as client:
        read = client.get(TASK_CONFIG[0])
        assert read.status_code == 200, read.text
        saved = client.post(
            TASK_CONFIG[1], json={**read.json(), "SYSTEM_MODEL": "", "SYSTEM_MODEL_EXTERNAL": ""}
        )
    assert saved.status_code == 200, saved.text

    answered = _autocomplete_for_an_agent_chat(make_user())

    assert answered.status_code == 200, f"autocompletion in an agent chat failed: {answered.text}"
    assert "choices" not in answered.json(), answered.json()
    assert [body for body in upstream.chat_requests() if reply.answering("herons")(body)] == [], (
        "the agent model was asked to autocomplete"
    )


def test_a_task_override_model_the_user_cannot_read_is_refused_until_shared(
    tasks_on, admin, make_user, upstream
):
    gated_model = tasks_on
    reader = make_user()
    with admin.client() as client:
        read = client.get(TASK_CONFIG[0])
        assert read.status_code == 200, read.text
        saved = client.post(
            TASK_CONFIG[1],
            json={**read.json(), "TITLE_GENERATION_MODEL": gated_model},
        )
    assert saved.status_code == 200, saved.text

    with _workspace_entry(admin, gated_model, []):
        refused = _run_task(reader, "title", "mock-model")

    assert refused.status_code >= 400, (
        f"a user ran title generation via unshared override {gated_model}: {refused.text[:200]}"
    )
    assert [body for body in upstream.chat_requests() if body.get("model") == gated_model] == [], (
        f"unshared override {gated_model} was called for a user without access"
    )

    upstream.queue(
        reply.text(
            '{"title": "Heron fishing"}', match=lambda body: body.get("model") == gated_model
        )
    )
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with _workspace_entry(admin, gated_model, [grant]):
        answered = _run_task(reader, "title", "mock-model")

    assert answered.status_code == 200, answered.text
    models = [
        body["model"] for body in upstream.chat_requests() if body.get("model") == gated_model
    ]
    assert models == [gated_model], f"expected one call to {gated_model}, got {models}"
