"""API integration tests for /api/v1/system_model/*.

Targets task-orchestration endpoints and per-task model overrides: title,
follow-up, tags, query and autocomplete generation.

Discriminates: the empty-model title test fails before e5c8f8110 (#24604, returns 404).
The per-task model override config, precedence, isolation and fallback tests pass on
dev 9b97a5ae8 and fail on 9b97a5ae8^ (per-task model fields are absent from config and
all tasks route only to the global System Model or chat model).
"""

from __future__ import annotations

import contextlib
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply

SYSTEM_MODEL_CONFIG = "/api/v1/system_model/config"
SYSTEM_MODEL_CONFIG_UPDATE = "/api/v1/system_model/config/update"

PER_TASK_MODEL_KEYS = (
    "TITLE_GENERATION_MODEL",
    "FOLLOW_UP_GENERATION_MODEL",
    "TAGS_GENERATION_MODEL",
    "QUERY_GENERATION_MODEL",
    "AUTOCOMPLETE_GENERATION_MODEL",
)

ALL_TASKS_ENABLED = {
    "ENABLE_TITLE_GENERATION": True,
    "ENABLE_FOLLOW_UP_GENERATION": True,
    "ENABLE_TAGS_GENERATION": True,
    "ENABLE_RETRIEVAL_QUERY_GENERATION": True,
    "ENABLE_SEARCH_QUERY_GENERATION": True,
    "ENABLE_AUTOCOMPLETE_GENERATION": True,
}

EMPTY_OVERRIDES = {key: "" for key in PER_TASK_MODEL_KEYS}


@pytest.fixture
def title_generation_on(admin, preserve) -> None:
    """The shared instance keeps title generation off; this test needs the endpoint live."""
    preserve("tasks")
    with admin.client() as client:
        current_resp = client.get(SYSTEM_MODEL_CONFIG)
        assert current_resp.status_code == 200, current_resp.text
        enabled = {**current_resp.json(), "ENABLE_TITLE_GENERATION": True}
        client.post(SYSTEM_MODEL_CONFIG_UPDATE, json=enabled).raise_for_status()


@contextlib.contextmanager
def _public_models(admin, upstream, *prefixes: str) -> Iterator[list[str]]:
    """Register temporary provider models with public workspace read grants."""
    model_ids = [f"{prefix}-{uuid.uuid4().hex[:8]}" for prefix in prefixes]
    for model_id in model_ids:
        upstream.models.append(model_id)
    created: list[str] = []
    try:
        with admin.client() as client:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            for model_id in model_ids:
                resp = client.post(
                    "/api/v1/models/create",
                    json={
                        "id": model_id,
                        "base_model_id": None,
                        "name": model_id,
                        "meta": {},
                        "params": {},
                        "access_grants": [
                            {"principal_type": "user", "principal_id": "*", "permission": "read"}
                        ],
                    },
                )
                assert resp.status_code == 200, resp.text
                created.append(model_id)
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        yield model_ids
    finally:
        with admin.client() as client:
            for model_id in created:
                client.post("/api/v1/models/model/delete", json={"id": model_id})
        for model_id in model_ids:
            if model_id in upstream.models:
                upstream.models.remove(model_id)
        with admin.client() as client:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()


def _update_config(admin, **updates) -> dict:
    with admin.client() as client:
        current = client.get(SYSTEM_MODEL_CONFIG)
        assert current.status_code == 200, current.text
        updated = client.post(SYSTEM_MODEL_CONFIG_UPDATE, json={**current.json(), **updates})
        assert updated.status_code == 200, updated.text
        return updated.json()


def _task_request(task: str, chat_model: str, marker: str) -> tuple[str, dict, str]:
    messages = [
        {"role": "user", "content": f"Describe {marker}"},
        {"role": "assistant", "content": f"Notes about {marker}."},
    ]
    specs = {
        "title": (
            "/api/v1/system_model/title/completions",
            {"model": chat_model, "messages": messages},
            '{"title": "Marker Title"}',
        ),
        "follow_up": (
            "/api/v1/system_model/follow_up/completions",
            {"model": chat_model, "messages": messages},
            '{"follow_ups": ["What next?"]}',
        ),
        "tags": (
            "/api/v1/system_model/tags/completions",
            {"model": chat_model, "messages": messages},
            '{"tags": ["marker"]}',
        ),
        "query_retrieval": (
            "/api/v1/system_model/queries/completions",
            {"model": chat_model, "type": "retrieval", "messages": messages},
            '{"queries": ["marker lookup"]}',
        ),
        "query_search": (
            "/api/v1/system_model/queries/completions",
            {"model": chat_model, "type": "web_search", "messages": messages},
            '{"queries": ["marker search"]}',
        ),
        "autocomplete": (
            "/api/v1/system_model/auto/completions",
            {
                "model": chat_model,
                "type": "general",
                "prompt": f"Draft about {marker}",
                "messages": messages,
            },
            '{"text": " continues here."}',
        ),
    }
    return specs[task]


def _run_and_capture(actor, upstream, task: str, chat_model: str) -> dict:
    marker = f"task-route-{uuid.uuid4().hex[:10]}"
    path, body, answer = _task_request(task, chat_model, marker)
    matcher = reply.answering(marker)
    upstream.queue(reply.text(answer, match=matcher))
    with actor.client() as client:
        resp = client.post(path, json=body)
    assert resp.status_code == 200, f"{task} failed ({resp.status_code}): {resp.text}"
    seen = [req for req in upstream.chat_requests() if matcher(req)]
    assert len(seen) == 1, f"expected 1 upstream request for {task} ({marker}), got {len(seen)}"
    return seen[0]


@pytest.mark.api
@pytest.mark.auth_required
@pytest.mark.regression
@pytest.mark.requires_source
def test_generate_title_does_not_404_on_empty_model(make_user, title_generation_on: None):
    """Regression for open-webui/open-webui#24604.

    In v0.9.4-v0.9.5 (before e5c8f8110), the Sidebar's title-regenerate
    button could send an empty `model` to /api/v1/system_model/title/completions
    when the active branch of an edited chat referenced a model the
    sidebar couldn't resolve. The backend then fell through to the
    `if model_id not in models:` check and returned

        404 Not Found  {"detail": "Model '' was not found"}

    which surfaced as an unhelpful toast in the UI.

    Fixed in e5c8f8110 by gating the empty-model case earlier with a
    400 + a specific message ("No model specified for title generation
    ...").
    """
    with make_user().client() as client:
        resp = client.post(
            "/api/v1/system_model/title/completions",
            json={
                "model": "",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    try:
        body = resp.json()
    except ValueError:
        body = {}
    detail = body.get("detail", "") if isinstance(body, dict) else ""

    assert "Model '' was not found" not in detail, (
        f"Regression of open-webui/open-webui#24604: empty model_id still "
        f"falls through to the model-not-found check.\n"
        f"HTTP {resp.status_code}: {detail!r}"
    )
    assert resp.status_code == 400, (
        f"Expected HTTP 400 for empty model on title generation, got HTTP {resp.status_code}: "
        f"{resp.text}"
    )
    assert "No model specified" in detail or "model" in detail.lower(), (
        f"400 response detail should explain the missing-model case, got: {detail!r}"
    )


@pytest.mark.api
@pytest.mark.journey
@pytest.mark.requires_source
def test_per_task_model_overrides_round_trip_through_system_model_config(admin, preserve):
    preserve("tasks")
    with admin.client() as client:
        initial = client.get(SYSTEM_MODEL_CONFIG)
    assert initial.status_code == 200, initial.text
    initial_data = initial.json()
    for key in PER_TASK_MODEL_KEYS:
        assert key in initial_data, (
            f"missing {key} in {SYSTEM_MODEL_CONFIG}: {sorted(initial_data)}"
        )
        assert initial_data[key] == "", (
            f"expected empty default for {key}, got {initial_data[key]!r}"
        )

    desired = {key: f"model-{key.lower()}" for key in PER_TASK_MODEL_KEYS}
    saved = _update_config(admin, **desired)
    for key, value in desired.items():
        assert saved.get(key) == value, f"POST response mismatch for {key}: {saved.get(key)!r}"

    with admin.client() as client:
        reread = client.get(SYSTEM_MODEL_CONFIG)
    assert reread.status_code == 200, reread.text
    reread_data = reread.json()
    for key, value in desired.items():
        assert reread_data.get(key) == value, f"GET mismatch for {key}: {reread_data.get(key)!r}"

    cleared = _update_config(admin, **EMPTY_OVERRIDES)
    for key in PER_TASK_MODEL_KEYS:
        assert cleared.get(key) == "", f"clearing {key} left {cleared.get(key)!r}"


@pytest.mark.api
@pytest.mark.journey
@pytest.mark.requires_source
def test_each_task_model_override_beats_system_model_and_applies_params(
    admin, make_user, preserve, upstream
):
    preserve("tasks")
    caller = make_user()
    task_cases = [
        ("title", "TITLE_GENERATION_MODEL", "tags"),
        ("follow_up", "FOLLOW_UP_GENERATION_MODEL", "title"),
        ("tags", "TAGS_GENERATION_MODEL", "title"),
        ("query_retrieval", "QUERY_GENERATION_MODEL", "title"),
        ("query_search", "QUERY_GENERATION_MODEL", "title"),
        ("autocomplete", "AUTOCOMPLETE_GENERATION_MODEL", "title"),
    ]

    with _public_models(admin, upstream, "global-sys", "task-override") as [
        global_model,
        override_model,
    ]:
        for task_name, config_key, sibling_task in task_cases:
            _update_config(
                admin,
                **{
                    **ALL_TASKS_ENABLED,
                    **EMPTY_OVERRIDES,
                    "SYSTEM_MODEL": "",
                    "SYSTEM_MODEL_EXTERNAL": global_model,
                    "SYSTEM_MODEL_PARAMS": {"temperature": 0.17},
                    config_key: override_model,
                },
            )

            overridden_req = _run_and_capture(caller, upstream, task_name, "mock-model")
            assert overridden_req["model"] == override_model, (
                f"{task_name} routed to {overridden_req['model']!r}, expected {override_model!r}"
            )
            assert overridden_req.get("temperature") == 0.17, (
                f"SYSTEM_MODEL_PARAMS temperature missing on {task_name}: {overridden_req}"
            )

            sibling_req = _run_and_capture(caller, upstream, sibling_task, "mock-model")
            assert sibling_req["model"] == global_model, (
                f"overriding {config_key} leaked into {sibling_task}: got {sibling_req['model']!r}"
            )

            # With no global System Model, only the overridden task keeps its model.
            _update_config(admin, SYSTEM_MODEL="", SYSTEM_MODEL_EXTERNAL="")
            still_overridden = _run_and_capture(caller, upstream, task_name, "mock-model")
            assert still_overridden["model"] == override_model, (
                f"{task_name} lost its override when global System Model was cleared"
            )
            fallback_sibling = _run_and_capture(caller, upstream, sibling_task, "mock-model")
            assert fallback_sibling["model"] == "mock-model", (
                f"{sibling_task} should fall back to chat model, got {fallback_sibling['model']!r}"
            )


@pytest.mark.api
@pytest.mark.journey
@pytest.mark.requires_source
def test_invalid_or_agent_task_model_override_falls_back_cleanly(
    admin, make_user, preserve, upstream
):
    preserve("tasks")
    caller = make_user()
    agent_chat_model = "agent:harbour-terminal:opencode:big-model"

    with _public_models(admin, upstream, "global-sys", "task-override") as [
        global_model,
        override_model,
    ]:
        for bad_override in ("deleted-missing-model", "agent:harbour-terminal:opencode:other"):
            _update_config(
                admin,
                **{
                    **ALL_TASKS_ENABLED,
                    **EMPTY_OVERRIDES,
                    "SYSTEM_MODEL": "",
                    "SYSTEM_MODEL_EXTERNAL": global_model,
                    "TITLE_GENERATION_MODEL": bad_override,
                },
            )
            req = _run_and_capture(caller, upstream, "title", "mock-model")
            assert req["model"] == global_model, (
                f"bad override {bad_override!r} should fall back to {global_model!r}, "
                f"got {req['model']!r}"
            )

            _update_config(admin, SYSTEM_MODEL="", SYSTEM_MODEL_EXTERNAL="")
            chat_fallback = _run_and_capture(caller, upstream, "title", "mock-model")
            assert chat_fallback["model"] == "mock-model", (
                f"bad override {bad_override!r} without System Model should use chat model, "
                f"got {chat_fallback['model']!r}"
            )

        # Clearing an override falls back to System Model, then the chat model.
        _update_config(admin, SYSTEM_MODEL_EXTERNAL=global_model, TITLE_GENERATION_MODEL="")
        assert _run_and_capture(caller, upstream, "title", "mock-model")["model"] == global_model
        _update_config(admin, SYSTEM_MODEL_EXTERNAL="")
        assert _run_and_capture(caller, upstream, "title", "mock-model")["model"] == "mock-model"

        # Agent chats use per-task overrides even without a global System Model.
        _update_config(
            admin,
            **{
                **ALL_TASKS_ENABLED,
                **EMPTY_OVERRIDES,
                "SYSTEM_MODEL": "",
                "SYSTEM_MODEL_EXTERNAL": "",
                "TITLE_GENERATION_MODEL": override_model,
                "AUTOCOMPLETE_GENERATION_MODEL": override_model,
            },
        )
        assert (
            _run_and_capture(caller, upstream, "title", agent_chat_model)["model"] == override_model
        )
        assert (
            _run_and_capture(caller, upstream, "autocomplete", agent_chat_model)["model"]
            == override_model
        )

        # An agent override on an agent chat with no System Model skips cleanly.
        _update_config(
            admin,
            TITLE_GENERATION_MODEL="agent:harbour-terminal:opencode:other",
        )
        marker = f"agent-skip-{uuid.uuid4().hex[:8]}"
        path, body, _ = _task_request("title", agent_chat_model, marker)
        with caller.client() as client:
            skipped = client.post(path, json=body)
        assert skipped.status_code == 200, skipped.text
        assert "choices" not in skipped.json(), skipped.json()
        assert [req for req in upstream.chat_requests() if reply.answering(marker)(req)] == [], (
            "an agent task override must never send a completion request to upstream"
        )
