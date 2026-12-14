"""Pins tool creation from chat (v0.13.0, 91241306e; renamed to `manage_tool` in 392c87556).

The `manage_tool` builtin lets the model view, create and update a Python tool for the account it
chats with. It is offered to an admin and to a user with the workspace tools permission, and a tool
it creates is private: owned by that account, shared with nobody, listed in its own workspace and
hidden from everyone else. A user without the permission is not offered it, and calling it anyway
saves nothing. The model editor's Tool Creation switch (`meta.builtinTools.tools`) takes it off the
tools a model is offered and leaves the other builtins alone.

`manage_tool` also views and updates a workspace tool: view returns the source of a tool the
account can write and refuses one it can only read; update saves the given fields as a new
version with its commit message and keeps the others, the new source answers the next call,
an edit made elsewhere after the model's view makes the update fail with "Tool changed" and
survives, `server:` ids are refused and an account without write access changes nothing.

Discriminates: passes on dev 44c01de6f; the creation and switch tests fail on v0.12.5 (the builtin
does not exist, so it is never offered). In backend copies of v0.13.0, dropping the permission
checks of `get_builtin_tools` and `create_tool` (now `manage_tool`) turned the no-permission test
red (offered), and with the create route's check dropped too the call saved a tool; saving an
everyone-reads grant turned the admin's private tool test red; and ignoring `builtinTools.tools`
turned the switch test red.

Since dev 2a01914ff (#35240) tool methods run only as async def. Since dev 6a9c33768 a plain def
method is saved as async def and the tool works; only a plain def method the tool calls itself
stays plain, so that tool is refused and the model is told the reason naming the method. The
plain def test fails on 6a9c33768's parent (the whole tool is refused).
"""

from __future__ import annotations

import contextlib
import json
import re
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

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

TOOL_BUILDER = {"workspace": {"tools": True}}
SOURCE = '''class Tools:
    async def shout(self, text: str) -> str:
        """Say the text back in capitals.

        :param text: what to say
        """
        return text.upper()
'''


def tool_builder(admin, make_user):
    account = make_user()
    make_group(admin, [account], TOOL_BUILDER)
    return account


@contextlib.contextmanager
def created_from_chat(account, upstream, content: str = SOURCE) -> Iterator[tuple[str, dict]]:
    """Have the model call `manage_tool` to create a tool; yields the result and the request."""
    tag = uuid.uuid4().hex[:8]
    request = {
        "method": "create",
        "id": f"shouter_{tag}",
        "tool": {
            "name": f"Shouter {tag}",
            "description": f"Says things loudly {tag}",
            "content": content,
        },
    }
    with account.client() as client:
        result = run_tool(client, upstream, "manage_tool", request)
    try:
        yield result, request
    finally:
        with account.client() as client:
            client.delete(f"/api/v1/tools/id/{request['id']}/delete")


def offered(actor, upstream, **options) -> set[str]:
    with actor.client() as client:
        return offered_tools(client, upstream, **options)


def listed_ids(actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/tools/list")
    assert listed.status_code == 200, listed.text
    return {tool["id"] for tool in listed.json()}


@pytest.mark.parametrize("role", ["admin", "user with the tools permission"])
def test_a_tool_created_from_chat_is_private_to_its_creator(role, admin, make_user, upstream):
    creator = make_user(role="admin") if role == "admin" else tool_builder(admin, make_user)
    other_builder = tool_builder(admin, make_user)
    tools = offered(creator, upstream)
    assert "manage_tool" in tools, f"manage_tool is not offered: {sorted(tools)}"

    with created_from_chat(creator, upstream) as (result, request):
        tool_id = request["id"]
        expected = {"id": tool_id, "url": f"/workspace/tools/edit?id={tool_id}"}
        assert json.loads(result) == expected, result
        with creator.client() as client:
            stored = client.get(f"/api/v1/tools/id/{tool_id}")
        assert stored.status_code == 200, stored.text
        tool = stored.json()
        assert tool["user_id"] == creator.id, f"the tool belongs to {tool['user_id']}"
        assert tool["access_grants"] == [], f"the new tool is shared: {tool['access_grants']}"
        assert (tool["name"], tool["meta"]["description"]) == (
            request["tool"]["name"],
            request["tool"]["description"],
        )
        assert [spec["name"] for spec in tool["specs"]] == ["shout"], tool["specs"]
        assert tool_id in listed_ids(creator), "the tool is missing from its creator's workspace"

        assert tool_id not in listed_ids(other_builder), "another account's workspace lists it"
        with other_builder.client() as client:
            opened = client.get(f"/api/v1/tools/id/{tool_id}")
        assert opened.status_code == 401, f"another account opened it: {opened.status_code}"


def test_without_the_tools_permission_no_tool_is_created_from_chat(admin, make_user, upstream):
    account = make_user()
    tools = offered(account, upstream)
    assert "get_current_timestamp" in tools, sorted(tools)
    assert "manage_tool" not in tools, "manage_tool is offered without the permission"

    with created_from_chat(account, upstream) as (result, request):
        with admin.client() as client:
            stored = client.get(f"/api/v1/tools/id/{request['id']}")
    assert stored.status_code == 404, f"a tool was created ({result}): {stored.text}"


def test_plain_def_methods_are_saved_as_async_def_unless_the_tool_calls_them_itself(
    admin, upstream
):
    """Since dev 6a9c33768 plain def is rewritten on save; a method the tool calls stays refused."""
    plain_source = SOURCE.replace("async def shout", "def shout")
    with created_from_chat(admin, upstream, plain_source) as (result, request):
        tool_id = request["id"]
        assert json.loads(result) == {
            "id": tool_id,
            "url": f"/workspace/tools/edit?id={tool_id}",
        }, f"the plain def tool was not created, the model was told {result}"
        with admin.client() as client:
            stored = client.get(f"/api/v1/tools/id/{tool_id}")
            assert stored.status_code == 200, stored.text
            assert "async def shout" in stored.json()["content"], stored.json()["content"]
            shouted = run_tool(client, upstream, "shout", {"text": "hello"}, tool_ids=[tool_id])
        assert shouted == "HELLO", f"the saved tool answered {shouted!r}"

    calls_itself = plain_source.replace(
        "        return text.upper()\n",
        "        return text.upper()\n\n"
        "    async def shout_twice(self, text: str) -> str:\n"
        '        """Say the text back in capitals, twice.\n\n'
        "        :param text: what to say\n"
        '        """\n'
        "        return self.shout(text) * 2\n",
    )
    with created_from_chat(admin, upstream, calls_itself) as (result, request):
        with admin.client() as client:
            stored = client.get(f"/api/v1/tools/id/{request['id']}")

    error = json.loads(result).get("error", "")
    names_shout = re.search(r"\bshout\b", error)
    assert "async def" in error and names_shout, f"the model was told {result}"
    assert stored.status_code == 404, f"the self-calling plain def tool was created: {stored.text}"


@contextlib.contextmanager
def model_with(admin, builtin_tools: dict | None) -> Iterator[str]:
    """A native function calling model with these builtin tool switches; yields its id."""
    model_id = f"toolmaker-{uuid.uuid4().hex[:8]}"
    meta: dict = {"capabilities": {}}
    if builtin_tools is not None:
        meta["builtinTools"] = builtin_tools
    with admin.client() as client:
        made = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": model_id,
                "meta": meta,
                "params": {"function_calling": "native"},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert made.status_code == 200, made.text
        try:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_the_tool_creation_switch_takes_manage_tool_off_the_model(admin, upstream):
    with model_with(admin, None) as default_model:
        by_default = offered(admin, upstream, model=default_model)
    with model_with(admin, {"tools": False}) as switched_off:
        with_switch_off = offered(admin, upstream, model=switched_off)

    assert "manage_tool" in by_default, sorted(by_default)
    assert "manage_tool" not in with_switch_off, sorted(with_switch_off)
    assert "get_current_timestamp" in with_switch_off, sorted(with_switch_off)


CHANGED_ERROR = "Tool changed. View it again and reapply the edit."
WRITE_ACCESS_ERROR = "Write access to this tool required"
SERVER_ERROR = (
    "Tool servers are connections, not workspace tools; they can't be viewed or edited here."
)


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _loud_source(suffix: str) -> str:
    return SOURCE.replace("text.upper()", f'text.upper() + "{suffix}"')


@contextlib.contextmanager
def _workspace_tool(owner: Actor, content: str = SOURCE, grants: list[dict] | None = None):
    """A tool saved the way the tool editor does; yields its id."""
    tool_id = f"shouter_{_tag()}"
    with owner.client() as client:
        made = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": f"Shouter {tool_id}",
                "content": content,
                "meta": {"description": f"Says things loudly {tool_id}"},
                "access_grants": grants or [],
            },
        )
        assert made.status_code == 200, made.text
        try:
            yield tool_id
        finally:
            with owner.client() as fresh:
                fresh.delete(f"/api/v1/tools/id/{tool_id}/delete")


def _stored_tool(actor: Actor, tool_id: str) -> dict:
    with actor.client() as client:
        response = client.get(f"/api/v1/tools/id/{tool_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _history_entry(actor: Actor, tool_id: str, version_id: str) -> dict:
    with actor.client() as client:
        response = client.get(f"/api/v1/tools/id/{tool_id}/history/{version_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _requests_answering(upstream, prompt: str) -> list[dict]:
    answering = reply.answering(prompt)
    return [request for request in upstream.chat_requests() if answering(request)]


def _manage_tool_sequence(actor: Actor, upstream, *calls: dict) -> list[dict]:
    """Run several `manage_tool` calls in one chat turn; returns the parsed results in order."""
    prompt = f"manage workspace tool ({_tag()})"
    answering = reply.answering(prompt)
    upstream.queue(
        *[
            reply.tool_call("manage_tool", arguments, call_id=f"call_{index}", match=answering)
            for index, arguments in enumerate(calls, start=1)
        ],
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        _, message = ask(client, prompt)
    assert message["content"] == "done", f"the chat turn did not finish cleanly: {message}"
    final_messages = reply.conversation(_requests_answering(upstream, prompt)[-1])
    results = {
        entry["tool_call_id"]: json.loads(entry["content"])
        for entry in final_messages
        if entry["role"] == "tool"
    }
    assert len(results) == len(calls), f"not every manage_tool call returned: {results}"
    return [results[f"call_{index}"] for index in range(1, len(calls) + 1)]


def test_viewing_a_tool_returns_its_source_only_to_an_account_that_can_write_it(
    admin, make_user, upstream
):
    owner = tool_builder(admin, make_user)
    reader = tool_builder(admin, make_user)
    writer = tool_builder(admin, make_user)
    secret_source = _loud_source(f" secret-{_tag()}")
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with _workspace_tool(owner, secret_source, grants) as tool_id:
        stored = _stored_tool(owner, tool_id)
        (viewed,) = _manage_tool_sequence(owner, upstream, {"method": "view", "id": tool_id})
        assert viewed == {
            "id": tool_id,
            "tool": {
                "name": stored["name"],
                "description": stored["meta"]["description"],
                "content": secret_source,
            },
        }, f"view returned {viewed}"

        (by_writer,) = _manage_tool_sequence(writer, upstream, {"method": "view", "id": tool_id})
        assert by_writer["tool"]["content"] == secret_source, by_writer

        with reader.client() as client:
            refused = json.loads(
                run_tool(client, upstream, "manage_tool", {"method": "view", "id": tool_id})
            )
            sent_to_provider = json.dumps(upstream.chat_requests()[-1])
        assert refused == {"error": WRITE_ACCESS_ERROR}, f"a reader was told {refused}"
        assert secret_source not in sent_to_provider, "the source leaked to a read-only account"


def test_updating_a_tool_saves_a_new_version_and_keeps_the_fields_not_given(
    admin, make_user, upstream
):
    owner = tool_builder(admin, make_user)
    reader = make_user()
    grants = [grant("user", reader.id, "read")]
    with _workspace_tool(owner, SOURCE, grants) as tool_id:
        before = _stored_tool(owner, tool_id)
        new_source = _loud_source("!!")
        viewed, by_source, by_description, broken = _manage_tool_sequence(
            owner,
            upstream,
            {"method": "view", "id": tool_id},
            {
                "method": "update",
                "id": tool_id,
                "tool": {"content": new_source},
                "commit_message": "shout louder",
            },
            {
                "method": "update",
                "id": tool_id,
                "tool": {"description": "Now describes itself better"},
            },
            {"method": "update", "id": tool_id, "tool": {"content": "class Tools(:\n"}},
        )
        assert viewed["tool"]["content"] == SOURCE, viewed
        expected = {"id": tool_id, "url": f"/workspace/tools/edit?id={tool_id}"}
        assert by_source == expected, f"update returned {by_source}"
        assert by_description == expected, f"update returned {by_description}"
        assert "error" in broken, f"a source that does not load was saved: {broken}"

        after = _stored_tool(owner, tool_id)
        assert after["content"] == new_source, "the broken source replaced the saved one"
        assert after["name"] == before["name"], "an update without a name changed it"
        assert after["meta"]["description"] == "Now describes itself better", after["meta"]
        assert after["access_grants"] == before["access_grants"] != [], after["access_grants"]
        assert after["user_id"] == owner.id
        assert after["version_id"] != before["version_id"]
        assert [spec["name"] for spec in after["specs"]] == ["shout"], after["specs"]

        by_description_version = _history_entry(owner, tool_id, after["version_id"])
        source_version = _history_entry(owner, tool_id, by_description_version["parent_id"])
        assert source_version["commit_message"] == "shout louder", source_version
        assert source_version["parent_id"] == before["version_id"], source_version
        assert source_version["snapshot"]["content"] == new_source, source_version
        assert by_description_version["snapshot"]["content"] == new_source

        with owner.client() as client:
            shouted = run_tool(client, upstream, "shout", {"text": "hi"}, tool_ids=[tool_id])
        assert shouted == "HI!!", f"the tool still answers with its old source: {shouted!r}"
        assert _stored_tool(reader, tool_id)["meta"]["description"] == (
            "Now describes itself better"
        ), "the account the tool is shared with does not see the update"


def test_an_update_after_an_edit_made_elsewhere_fails_and_leaves_the_other_edit(
    admin, make_user, upstream
):
    owner = tool_builder(admin, make_user)
    with _workspace_tool(owner) as tool_id:
        prompt = f"update tool safely ({_tag()})"
        answering = reply.answering(prompt)
        view_done = threading.Event()
        edit_done = threading.Event()

        def after_first_view(body: dict) -> bool:
            if not answering(body):
                return False
            seen = any(
                entry.get("role") == "tool" and entry.get("tool_call_id") == "call_1"
                for entry in body.get("messages", [])
            )
            if seen:
                view_done.set()
            return seen

        def update_call(call_id: str, source: str, **options):
            arguments = {"method": "update", "id": tool_id, "tool": {"content": source}}
            return reply.tool_call("manage_tool", arguments, call_id=call_id, **options)

        upstream.queue(
            reply.tool_call(
                "manage_tool", {"method": "view", "id": tool_id}, call_id="call_1", match=answering
            ),
            update_call("call_2", _loud_source("?stale"), match=after_first_view, hold=edit_done),
            reply.tool_call(
                "manage_tool", {"method": "view", "id": tool_id}, call_id="call_3", match=answering
            ),
            update_call("call_4", _loud_source("?merged"), match=answering),
            reply.text("done", match=answering),
        )

        elsewhere = _loud_source("?elsewhere")
        with owner.client() as client:
            turn = send_message(client, prompt)
            try:
                assert view_done.wait(timeout=30), "manage_tool view never completed"
                current = _stored_tool(owner, tool_id)
                edited = client.post(
                    f"/api/v1/tools/id/{tool_id}/update",
                    json={
                        "id": tool_id,
                        "name": current["name"],
                        "content": elsewhere,
                        "meta": current["meta"],
                    },
                )
                assert edited.status_code == 200, edited.text
            finally:
                edit_done.set()
            message = wait_for_reply(client, turn)

        assert message["content"] == "done", f"the chat turn did not finish cleanly: {message}"
        final_messages = reply.conversation(_requests_answering(upstream, prompt)[-1])
        results = {
            entry["tool_call_id"]: json.loads(entry["content"])
            for entry in final_messages
            if entry["role"] == "tool"
        }
        assert results["call_1"]["tool"]["content"] == SOURCE, results["call_1"]
        assert results["call_2"] == {"error": CHANGED_ERROR}, (
            f"the stale update was not refused: {results['call_2']}"
        )
        assert results["call_3"]["tool"]["content"] == elsewhere, (
            f"the other edit did not survive the refused update: {results['call_3']}"
        )
        assert "error" not in results["call_4"], f"updating after a new view failed: {results}"
        assert _stored_tool(owner, tool_id)["content"] == _loud_source("?merged")


def test_server_ids_are_refused_by_every_method_and_nothing_changes(admin, make_user, upstream):
    owner = tool_builder(admin, make_user)
    with _workspace_tool(owner) as tool_id:
        before = _stored_tool(owner, tool_id)
        with owner.client() as client:
            workspace_before = {tool["id"] for tool in client.get("/api/v1/tools/list").json()}
        server_id = f"server:{_tag()}"
        results = _manage_tool_sequence(
            owner,
            upstream,
            {"method": "view", "id": server_id},
            {"method": "update", "id": server_id, "tool": {"content": _loud_source("x")}},
            {"method": "create", "id": server_id, "tool": {"name": "S", "content": SOURCE}},
        )
        for method, result in zip(("view", "update", "create"), results):
            assert result == {"error": SERVER_ERROR}, f"{method} on a server id returned {result}"
        assert _stored_tool(owner, tool_id) == before
        with owner.client() as client:
            workspace_after = {tool["id"] for tool in client.get("/api/v1/tools/list").json()}
        assert workspace_after == workspace_before, "a tool appeared in the workspace"


def test_an_account_without_write_access_cannot_update_a_tool_through_the_model(
    admin, make_user, upstream
):
    owner = tool_builder(admin, make_user)
    reader = tool_builder(admin, make_user)
    stranger = tool_builder(admin, make_user)
    writer = tool_builder(admin, make_user)
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with _workspace_tool(owner, SOURCE, grants) as tool_id:
        before = _stored_tool(owner, tool_id)
        update = {"method": "update", "id": tool_id, "tool": {"content": _loud_source("#")}}
        for label, actor in (("reader", reader), ("stranger", stranger)):
            with actor.client() as client:
                refused = json.loads(run_tool(client, upstream, "manage_tool", update))
            assert "error" in refused, f"the {label} updated the tool: {refused}"
            if label == "reader":
                assert refused == {"error": WRITE_ACCESS_ERROR}, refused
            assert _stored_tool(owner, tool_id) == before, f"the {label} changed the tool"

        (saved,) = _manage_tool_sequence(writer, upstream, update)
        assert saved == {"id": tool_id, "url": f"/workspace/tools/edit?id={tool_id}"}, saved
        assert _stored_tool(owner, tool_id)["content"] == _loud_source("#")
