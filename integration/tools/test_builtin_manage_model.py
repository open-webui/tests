"""Journey: creating, viewing and editing workspace models from chat (`manage_model`, v0.14.0).

Introduced in upstream 9421624f4. The `manage_model` builtin lets the model view, create and
update workspace models for the account it chats with. It is offered to an admin and to a user
with the `workspace.models` permission, and is gated off when `meta.builtinTools.models` is
false on the model. Creating a model saves a private workspace model (`access_grants=[]`) that
inherits the chat's underlying `base_model_id` when omitted and stores the system prompt,
description, suggestions, `tool_ids`, `skill_ids` and `knowledge`. Viewing reads the stored
configuration (defaulting to the chat's model when `id` is omitted) and records its version in
the chat turn; updating saves only the changed fields as a new version, refuses stale updates
after an out-of-band edit until the model is viewed again and refuses callers without write
access without leaking the system prompt.

Discriminates: passes on dev d740c114f. In a backend copy of dev d740c114f, saving an
everyone-reads grant on `create` turned the admin create test red, using the preset id instead
of unwrapping `base_model_id` turned the non-admin create test red, dropping the version check
turned the stale-update test red, dropping the `write_access` check turned the write-access test
red and offering `manage_model` unconditionally in `get_builtin_tools` turned the permission and
`builtinTools.models` switch tests red.
"""

from __future__ import annotations

import contextlib
import json
import threading
import uuid
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from harness.chat import ask, send_message, wait_for_reply
from harness.python_tools import EVERYONE_READS
from harness.tool_calls import offered_tools, run_tool
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

MODEL_BUILDER = {"workspace": {"models": True}}
CONFLICT_ERROR = "Model changed. View it again and reapply the edit."
WRITE_ACCESS_ERROR = "Write access to this model required"
TOOL_SOURCE = '''class Tools:
    async def ping(self) -> str:
        """Return pong."""
        return "pong"
'''


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _model_builder(admin: Actor, make_user) -> Actor:
    account = make_user()
    make_group(admin, [account], MODEL_BUILDER)
    return account


def _offered(actor: Actor, upstream, **options) -> set[str]:
    with actor.client() as client:
        return offered_tools(client, upstream, **options)


def _listed_ids(actor: Actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/models/list")
    assert listed.status_code == 200, listed.text
    return {item["id"] for item in listed.json().get("items", [])}


def _stored_model(actor: Actor, model_id: str) -> dict:
    with actor.client() as client:
        response = client.get("/api/v1/models/model", params={"id": model_id})
    assert response.status_code == 200, response.text
    return response.json()


def _history_entry(actor: Actor, model_id: str, version_id: str) -> dict:
    with actor.client() as client:
        response = client.get(f"/api/v1/models/model/history/{version_id}", params={"id": model_id})
    assert response.status_code == 200, response.text
    return response.json()


def _requests_answering(upstream, prompt: str) -> list[dict]:
    answering = reply.answering(prompt)
    return [request for request in upstream.chat_requests() if answering(request)]


def _run_manage_model_sequence(actor: Actor, upstream, *calls: dict, **chat_options) -> list[dict]:
    """Run several `manage_model` calls sequentially in one chat turn; returns parsed results."""
    prompt = f"manage workspace model ({_tag()})"
    answering = reply.answering(prompt)
    upstream.queue(
        *[
            reply.tool_call("manage_model", arguments, call_id=f"call_{index}", match=answering)
            for index, arguments in enumerate(calls, start=1)
        ],
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        _, message = ask(client, prompt, **chat_options)
    assert message["content"] == "done", f"chat turn did not finish cleanly: {message}"
    final_messages = reply.conversation(_requests_answering(upstream, prompt)[-1])
    results = {
        entry["tool_call_id"]: json.loads(entry["content"])
        for entry in final_messages
        if entry["role"] == "tool"
    }
    assert len(results) == len(calls), f"not every manage_model call returned: {results}"
    return [results[f"call_{index}"] for index in range(1, len(calls) + 1)]


@contextlib.contextmanager
def _workspace_model(
    owner: Actor,
    *,
    system: str = "You are a harbour assistant.",
    description: str = "Harbour preset",
    suggestions: list[str] | None = None,
    tool_ids: list[str] | None = None,
    skill_ids: list[str] | None = None,
    knowledge: list[dict] | None = None,
    builtin_tools: dict | None = None,
    extra_params: dict | None = None,
    access_grants: list[dict] | None = None,
) -> Iterator[str]:
    model_id = f"preset-{_tag()}"
    meta: dict = {"description": description, "capabilities": {}}
    if suggestions is not None:
        meta["suggestion_prompts"] = [{"content": item} for item in suggestions]
    if tool_ids is not None:
        meta["toolIds"] = tool_ids
    if skill_ids is not None:
        meta["skillIds"] = skill_ids
    if knowledge is not None:
        meta["knowledge"] = knowledge
    if builtin_tools is not None:
        meta["builtinTools"] = builtin_tools
    params: dict = {"function_calling": "native", "system": system, **(extra_params or {})}
    form = {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": f"Preset {model_id}",
        "meta": meta,
        "params": params,
        "access_grants": access_grants if access_grants is not None else [EVERYONE_READS],
    }
    with owner.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        try:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


@contextlib.contextmanager
def _attachments(admin: Actor, uploader: Actor) -> Iterator[dict]:
    """Create a real tool, skill, knowledge collection and uploaded file for attaching."""
    suffix = _tag()
    tool_id = f"harbour_ping_{suffix}"
    skill_id = f"harbour-skill-{suffix}"
    knowledge_id: str | None = None
    file_id: str | None = None
    with admin.client() as admin_client:
        made_tool = admin_client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": f"Harbour Ping {suffix}",
                "content": TOOL_SOURCE,
                "meta": {"description": "Ping tool"},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert made_tool.status_code == 200, made_tool.text

        made_skill = admin_client.post(
            "/api/v1/skills/create",
            json={
                "id": skill_id,
                "name": f"Harbour Skill {suffix}",
                "description": "Harbour checklist",
                "files": [{"path": "SKILL.md", "content": "Check berth availability."}],
            },
        )
        assert made_skill.status_code == 200, made_skill.text
        shared_skill = admin_client.post(
            f"/api/v1/skills/id/{skill_id}/access/update",
            json={"access_grants": [EVERYONE_READS]},
        )
        assert shared_skill.status_code == 200, shared_skill.text

        made_kb = admin_client.post(
            "/api/v1/knowledge/create",
            json={
                "name": f"Harbour Handbook {suffix}",
                "description": "Port procedures",
                "access_grants": [EVERYONE_READS],
            },
        )
        assert made_kb.status_code == 200, made_kb.text
        knowledge_id = made_kb.json()["id"]

    with uploader.client() as uploader_client:
        uploaded = uploader_client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": (f"tides-{suffix}.txt", b"High tide at noon.", "text/plain")},
        )
        assert uploaded.status_code == 200, uploaded.text
        file_id = uploaded.json()["id"]

    try:
        yield {
            "tool_id": tool_id,
            "skill_id": skill_id,
            "knowledge": [
                {"id": knowledge_id, "name": f"Harbour Handbook {suffix}", "type": "collection"},
                {"id": file_id, "name": f"tides-{suffix}.txt", "type": "file"},
            ],
        }
    finally:
        with admin.client() as admin_client:
            admin_client.delete(f"/api/v1/tools/id/{tool_id}/delete")
            admin_client.delete(f"/api/v1/skills/id/{skill_id}/delete")
            if knowledge_id:
                admin_client.delete(f"/api/v1/knowledge/{knowledge_id}/delete")
        if file_id:
            with uploader.client() as uploader_client:
                uploader_client.delete(f"/api/v1/files/{file_id}")


@pytest.mark.parametrize("role", ["admin", "user with the models permission"])
def test_a_model_created_from_chat_is_private_inherits_base_model_and_saves_fields(
    role, admin, make_user, upstream
):
    creator = make_user(role="admin") if role == "admin" else _model_builder(admin, make_user)
    other_builder = _model_builder(admin, make_user)

    tools = _offered(creator, upstream)
    assert "manage_model" in tools, f"manage_model is not offered to {role}: {sorted(tools)}"

    model_id = f"harbour-helper-{_tag()}"
    suggestions = ["Check berth 3", "Summarize today's arrivals"]

    with _workspace_model(admin) as chat_preset, _attachments(admin, creator) as attached:
        arguments = {
            "method": "create",
            "id": model_id,
            "model": {
                "name": f"Harbour Helper {_tag()}",
                "description": "Answers port dispatch questions.",
                "system": "Answer concisely using harbour logs.",
                "suggestions": suggestions,
                "tool_ids": [attached["tool_id"]],
                "skill_ids": [attached["skill_id"]],
                "knowledge": attached["knowledge"],
            },
        }
        try:
            with creator.client() as client:
                raw_result = run_tool(
                    client, upstream, "manage_model", arguments, model=chat_preset
                )
            assert json.loads(raw_result) == {
                "id": model_id,
                "url": f"/workspace/models/edit?id={model_id}",
                "chat_url": f"/?models={model_id}",
            }, f"manage_model create returned unexpected payload: {raw_result}"

            stored = _stored_model(creator, model_id)
            assert stored["user_id"] == creator.id, f"model belongs to {stored['user_id']}"
            assert stored["access_grants"] == [], (
                f"model created from chat should be private: {stored['access_grants']}"
            )
            assert stored["base_model_id"] == MOCK_MODEL_ID, (
                f"omitted base_model_id should inherit underlying base model {MOCK_MODEL_ID}, "
                f"got {stored['base_model_id']!r}"
            )
            assert stored["name"] == arguments["model"]["name"]
            assert stored["params"]["system"] == arguments["model"]["system"]
            assert stored["meta"]["description"] == arguments["model"]["description"]
            assert stored["meta"]["suggestion_prompts"] == [
                {"content": item} for item in suggestions
            ]
            assert stored["meta"]["toolIds"] == [attached["tool_id"]]
            assert stored["meta"]["skillIds"] == [attached["skill_id"]]
            assert stored["meta"]["knowledge"] == attached["knowledge"]

            assert model_id in _listed_ids(creator), "created model is missing from creator's list"
            assert model_id not in _listed_ids(other_builder), (
                "private model appeared in another account's workspace list"
            )
            with other_builder.client() as client:
                opened = client.get("/api/v1/models/model", params={"id": model_id})
            assert opened.status_code == 401, (
                f"another account opened private model: HTTP {opened.status_code}"
            )
        finally:
            with admin.client() as client:
                client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_creating_from_a_base_model_chat_inherits_that_base_model(admin, upstream):
    model_id = f"base-child-{_tag()}"
    arguments = {
        "method": "create",
        "id": model_id,
        "model": {
            "name": f"Base Child {_tag()}",
            "system": "Keep answers brief.",
        },
    }
    try:
        with admin.client() as client:
            raw_result = run_tool(client, upstream, "manage_model", arguments, model=MOCK_MODEL_ID)
        assert json.loads(raw_result)["id"] == model_id, raw_result
        stored = _stored_model(admin, model_id)
        assert stored["base_model_id"] == MOCK_MODEL_ID, (
            f"expected base_model_id {MOCK_MODEL_ID!r}, got {stored['base_model_id']!r}"
        )
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_viewing_then_updating_a_model_preserves_unspecified_fields_and_records_a_version(
    admin, make_user, upstream
):
    owner = _model_builder(admin, make_user)
    with (
        _attachments(admin, owner) as attached,
        _workspace_model(
            owner,
            system="Initial harbour instructions.",
            description="Original description.",
            suggestions=["Old starter"],
            tool_ids=[attached["tool_id"]],
            skill_ids=[attached["skill_id"]],
            knowledge=attached["knowledge"],
            extra_params={"temperature": 0.3},
        ) as model_id,
    ):
        before = _stored_model(owner, model_id)

        viewed, updated = _run_manage_model_sequence(
            owner,
            upstream,
            {"method": "view"},
            {
                "method": "update",
                "model": {
                    "system": "Revised harbour instructions.",
                    "suggestions": ["New starter A", "New starter B"],
                },
                "commit_message": "tighten instructions",
            },
            model=model_id,
        )

        assert viewed == {
            "id": model_id,
            "model": {
                "name": before["name"],
                "system": "Initial harbour instructions.",
                "description": "Original description.",
                "suggestions": ["Old starter"],
                "base_model_id": MOCK_MODEL_ID,
                "tool_ids": [attached["tool_id"]],
                "skill_ids": [attached["skill_id"]],
                "knowledge": attached["knowledge"],
            },
        }, f"view returned unexpected model payload: {viewed}"
        assert updated == {
            "id": model_id,
            "url": f"/workspace/models/edit?id={model_id}",
        }, f"update returned unexpected payload: {updated}"

        after = _stored_model(owner, model_id)
        assert after["version_id"] != before["version_id"], "update did not advance version_id"
        assert after["params"]["system"] == "Revised harbour instructions."
        assert after["params"]["temperature"] == 0.3, "unspecified model param was lost on update"
        assert after["meta"]["description"] == "Original description."
        assert after["meta"]["toolIds"] == [attached["tool_id"]]
        assert after["meta"]["skillIds"] == [attached["skill_id"]]
        assert after["meta"]["knowledge"] == attached["knowledge"]
        assert after["meta"]["suggestion_prompts"] == [
            {"content": "New starter A"},
            {"content": "New starter B"},
        ]

        version = _history_entry(owner, model_id, after["version_id"])
        assert version["parent_id"] == before["version_id"], version
        assert version["commit_message"] == "tighten instructions", version


def test_a_stale_update_after_an_out_of_band_edit_is_rejected_until_viewed_again(
    admin, make_user, upstream
):
    owner = _model_builder(admin, make_user)
    with _workspace_model(owner, system="First draft.") as model_id:
        prompt = f"update model safely ({_tag()})"
        answering = reply.answering(prompt)
        view_done = threading.Event()
        edit_done = threading.Event()

        def after_first_view(body: dict) -> bool:
            if not answering(body):
                return False
            has_first_view = any(
                entry.get("role") == "tool" and entry.get("tool_call_id") == "call_1"
                for entry in body.get("messages", [])
            )
            if has_first_view:
                view_done.set()
            return has_first_view

        upstream.queue(
            reply.tool_call(
                "manage_model",
                {"method": "view", "id": model_id},
                call_id="call_1",
                match=answering,
            ),
            reply.tool_call(
                "manage_model",
                {"method": "update", "id": model_id, "model": {"system": "Stale overwrite."}},
                call_id="call_2",
                match=after_first_view,
                hold=edit_done,
            ),
            reply.tool_call(
                "manage_model",
                {"method": "view", "id": model_id},
                call_id="call_3",
                match=answering,
            ),
            reply.tool_call(
                "manage_model",
                {
                    "method": "update",
                    "id": model_id,
                    "model": {"system": "Merged after refresh."},
                    "commit_message": "reapply edit",
                },
                call_id="call_4",
                match=answering,
            ),
            reply.text("done", match=answering),
        )

        with owner.client() as client:
            turn = send_message(client, prompt)
            try:
                assert view_done.wait(timeout=30), "manage_model view never completed"
                current = _stored_model(owner, model_id)
                out_of_band = client.post(
                    "/api/v1/models/model/update",
                    json={
                        "id": model_id,
                        "base_model_id": current["base_model_id"],
                        "name": current["name"],
                        "meta": current["meta"],
                        "params": {**current["params"], "system": "Out-of-band edit."},
                    },
                )
                assert out_of_band.status_code == 200, out_of_band.text
                assert out_of_band.json()["version_id"] != current["version_id"]
            finally:
                edit_done.set()
            message = wait_for_reply(client, turn)

        assert message["content"] == "done", f"chat turn did not finish cleanly: {message}"
        final_messages = reply.conversation(_requests_answering(upstream, prompt)[-1])
        results = {
            entry["tool_call_id"]: json.loads(entry["content"])
            for entry in final_messages
            if entry["role"] == "tool"
        }

        assert results["call_1"]["model"]["system"] == "First draft.", results["call_1"]
        assert results["call_2"] == {"error": CONFLICT_ERROR}, (
            f"stale update was not rejected cleanly: {results['call_2']}"
        )
        assert results["call_3"]["model"]["system"] == "Out-of-band edit.", (
            f"out-of-band edit did not survive the rejected stale update: {results['call_3']}"
        )
        assert results["call_4"] == {
            "id": model_id,
            "url": f"/workspace/models/edit?id={model_id}",
        }, f"update after re-viewing failed: {results['call_4']}"

        after = _stored_model(owner, model_id)
        assert after["params"]["system"] == "Merged after refresh."
        version = _history_entry(owner, model_id, after["version_id"])
        assert version["commit_message"] == "reapply edit", version


def test_only_accounts_with_write_access_can_view_or_update_a_model(admin, make_user, upstream):
    owner = _model_builder(admin, make_user)
    reader = _model_builder(admin, make_user)
    writer = _model_builder(admin, make_user)
    stranger = _model_builder(admin, make_user)
    secret = f"secret dock code {_tag()}"

    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with _workspace_model(owner, system=secret, access_grants=grants) as model_id:
        before = _stored_model(owner, model_id)

        for label, actor in (("reader", reader), ("stranger", stranger)):
            with actor.client() as client:
                view_raw = run_tool(
                    client, upstream, "manage_model", {"method": "view", "id": model_id}
                )
                sent_after_view = json.dumps(upstream.chat_requests()[-1])
                update_raw = run_tool(
                    client,
                    upstream,
                    "manage_model",
                    {
                        "method": "update",
                        "id": model_id,
                        "model": {"system": f"hijacked by {label}"},
                    },
                )
            view_result = json.loads(view_raw)
            update_result = json.loads(update_raw)
            assert "error" in view_result, (
                f"{label} viewed a model without write access: {view_result}"
            )
            assert "error" in update_result, (
                f"{label} updated a model without write access: {update_result}"
            )
            if label == "reader":
                assert view_result["error"] == WRITE_ACCESS_ERROR, view_result
                assert update_result["error"] == WRITE_ACCESS_ERROR, update_result
            assert secret not in sent_after_view, (
                f"the model's system prompt leaked to {label}'s provider request"
            )

        unchanged = _stored_model(owner, model_id)
        assert unchanged["version_id"] == before["version_id"]
        assert unchanged["params"]["system"] == secret

        viewed, updated = _run_manage_model_sequence(
            writer,
            upstream,
            {"method": "view", "id": model_id},
            {"method": "update", "id": model_id, "model": {"system": "Updated by writer."}},
        )
        assert viewed["model"]["system"] == secret, viewed
        assert updated == {
            "id": model_id,
            "url": f"/workspace/models/edit?id={model_id}",
        }, updated
        after_writer = _stored_model(owner, model_id)
        assert after_writer["params"]["system"] == "Updated by writer."


def test_without_the_models_permission_manage_model_is_not_offered_and_creates_nothing(
    admin, make_user, upstream
):
    account = make_user()
    tools = _offered(account, upstream)
    assert "get_current_timestamp" in tools, sorted(tools)
    assert "manage_model" not in tools, "manage_model is offered without workspace.models"

    model_id = f"unauthorised-model-{_tag()}"
    try:
        with account.client() as client:
            result = run_tool(
                client,
                upstream,
                "manage_model",
                {
                    "method": "create",
                    "id": model_id,
                    "model": {"name": "Should Not Exist", "system": "Denied."},
                },
            )
        with admin.client() as client:
            stored = client.get("/api/v1/models/model", params={"id": model_id})
        assert stored.status_code == 404, f"a model was created ({result}): {stored.text}"
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_the_models_builtin_switch_takes_manage_model_off_the_model(admin, upstream):
    with _workspace_model(admin, builtin_tools=None) as default_model:
        by_default = _offered(admin, upstream, model=default_model)
    with _workspace_model(admin, builtin_tools={"models": False}) as switched_off:
        with_switch_off = _offered(admin, upstream, model=switched_off)

    assert "manage_model" in by_default, sorted(by_default)
    assert "manage_model" not in with_switch_off, sorted(with_switch_off)
    assert "get_current_timestamp" in with_switch_off, sorted(with_switch_off)
