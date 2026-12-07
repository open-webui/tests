"""Journey: an admin tunes a function's valves and source, and users set a shared tool's valves.

An admin saves a function's valves, reads them back and the filter or pipe uses them on the very
next chat; a pipe whose valves need a value with no default installs, and answers once it is
saved. Saving new source replaces the running code on the next chat; source that does not
compile is refused, and the stored code stays switched on and keeps answering. On a shared tool,
anyone who may read the tool keeps their own user valves, while the tool's admin valves need
write access.

Since 0.13.0 a workspace tool can be switched off and on (9d1b4ef36). A switched-off tool leaves
the chat's tool picker and is no longer offered to the model, even in a chat that already had it
selected, and it does not run when the model calls it, also when it was switched off after the
reply started. Switching it on brings all of it back. Only the owner, a writer and the admin may
switch it.

Tool methods and function hooks run as async def. Dev 2a01914ff (#35240) refused a plain def
one; since dev 6a9c33768 saving a tool or a pipe, manifold, filter, action or event function
writes its plain def entry points as async def, leaves its helpers alone, and the saved plugin
runs with its saved valves. An entry point the plugin's own code calls stays plain def, so it is
still refused with an error naming it alone, and a refused update leaves the stored code running.

Discriminates: in a backend copy, the function valves update skipping its save turned both valves
tests red; the update route not replacing the cached module while the cache also ignored changed
source turned the updated-source test red; the update storing source whose load failed, and a
refused update switching the function off, each turned the refused-source test red; the tool
admin valves routes checking read in place of write turned the reader test red, and the user
valves routes checking write in place of read turned the user valves test red. Each left the
other tests green. The three switch tests fail on v0.12.5, which has no switch, and pass on
v0.13.0. In backend copies of v0.13.0: the chat's tool loading keeping a switched-off tool turned
the withheld test red (still offered); the tool list for the picker keeping it turned the same
test red (still listed); dropping the check made when a tool runs turned the under-way test red
(the tool ran); the switch route asking for read in place of write, and dropping its owner check,
each turned the who-may-switch test red. Each left the other switch tests green. The six saved
as async def tests fail on 6a9c33768's parent (the save is refused) and pass on dev 22fbeabe5. In
backend copies of 22fbeabe5: the save routes storing the submitted source turned all six red;
writing self-called entry points as async def turned both refusal tests and the refused update
test red; writing every method as async def turned the filter and tool tests red as well. Since
0.14.0, a stored tool or function that fails to load on a later request auto-disables itself and
returns a sanitized HTTP 400 without leaking raw exception text (2a01914ff, 9f42251b3), and
`POST /api/v1/functions/sync` accepts entries without `created_at`/`updated_at` while keeping
existing creation timestamps (836a434dc, #35244). In backend copies of dev c4588285f: re-raising
raw load errors without setting `is_active: False` or sanitizing to HTTP 400 turned the restart
auto-disable test red; reverting `SyncFunctionsForm` to require timestamps turned the function
sync test red.
"""

from __future__ import annotations

import ast
import textwrap
import threading
import time
import uuid
from pathlib import Path

import pytest

from harness import upstream as reply
from harness.access import Shareable, attempts, cast, grant
from harness.actors import admin_of
from harness.chat import ask, send_message, wait_for_reply
from harness.listener import json_answer
from harness.plugins import installed_function
from harness.python_tools import python_tool
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def source(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


TAGGING_FILTER = source(
    """
    from pydantic import BaseModel

    class Filter:
        class Valves(BaseModel):
            tag: str = "[default tag]"

        def __init__(self):
            self.valves = self.Valves()

        async def inlet(self, body):
            body["messages"][-1]["content"] += " " + self.valves.tag
            return body
    """
)

LABELLING_PIPE = source(
    """
    from pydantic import BaseModel

    class Pipe:
        class Valves(BaseModel):
            label: str = "default label"

        def __init__(self):
            self.valves = self.Valves()

        async def pipe(self, body):
            return f"answered by {self.valves.label}"
    """
)


KEYED_PIPE = source(
    """
    from pydantic import BaseModel

    class Pipe:
        class Valves(BaseModel):
            api_key: str

        valves = None

        async def pipe(self, body):
            return f"answered with key {self.valves.api_key}"
    """
)


def versioned_pipe(version: str) -> str:
    return source(
        f"""
        class Pipe:
            async def pipe(self, body):
                return "answered by version {version}"
        """
    )


UNCOMPILABLE_PIPE = source(
    """
    class Pipe:
        async def pipe(self, body)
            return "never compiled"
    """
)

VALVED_TOOL = source(
    """
    from pydantic import BaseModel

    class Tools:
        class Valves(BaseModel):
            api_key: str = ""

        class UserValves(BaseModel):
            nickname: str = ""

        def __init__(self):
            self.valves = self.Valves()

        async def ping(self) -> str:
            \"\"\"Answer pong.\"\"\"
            return "pong"
    """
)


def _save_function_valves(admin, function_id: str, valves: dict) -> None:
    with admin.client() as client:
        saved = client.post(f"/api/v1/functions/id/{function_id}/valves/update", json=valves)
    assert saved.status_code == 200, saved.text


def _stored_function_valves(admin, function_id: str) -> dict:
    with admin.client() as client:
        stored = client.get(f"/api/v1/functions/id/{function_id}/valves")
    assert stored.status_code == 200, stored.text
    return stored.json()


def _update_function_source(admin, function_id: str, content: str):
    form = {
        "id": function_id,
        "name": function_id,
        "content": content,
        "meta": {"description": "installed by a regression test"},
    }
    with admin.client() as client:
        return client.post(f"/api/v1/functions/id/{function_id}/update", json=form)


def _pipe_reply(admin, pipe_id: str) -> str:
    with admin.client() as client:
        client.get("/api/models").raise_for_status()
        _, message = ask(client, "who answers?", model=pipe_id)
    return message["content"]


def test_saved_filter_valves_are_read_back_and_used_on_the_next_chat(admin, make_user, upstream):
    chatter = make_user()
    with installed_function(admin, TAGGING_FILTER, is_global=True) as filter_id:
        with chatter.client() as client:
            ask(client, "first")
        _save_function_valves(admin, filter_id, {"tag": "[saved tag]"})
        stored = _stored_function_valves(admin, filter_id)
        with chatter.client() as client:
            ask(client, "second")

    sent = [reply.conversation(request)[-1]["content"] for request in upstream.chat_requests()]
    assert stored == {"tag": "[saved tag]"}
    assert sent == ["first [default tag]", "second [saved tag]"]


def test_saved_pipe_valves_shape_the_next_reply(admin):
    with installed_function(admin, LABELLING_PIPE) as pipe_id:
        before = _pipe_reply(admin, pipe_id)
        _save_function_valves(admin, pipe_id, {"label": "the saved label"})
        stored = _stored_function_valves(admin, pipe_id)
        after = _pipe_reply(admin, pipe_id)

    assert stored == {"label": "the saved label"}
    assert (before, after) == ("answered by default label", "answered by the saved label")


@pytest.mark.regression
def test_a_pipe_whose_valves_need_a_key_installs_and_answers_once_the_key_is_saved(admin):
    """Red on dev 3dd1db147: saving a function builds its Valves from the stored values, so a
    function with a required valve and nothing stored yet is refused and cannot be installed
    (open-webui/open-webui#32145, fixed by c9f9c4b1d)."""
    with installed_function(admin, KEYED_PIPE) as pipe_id:
        _save_function_valves(admin, pipe_id, {"api_key": "the saved key"})
        reply = _pipe_reply(admin, pipe_id)

    assert reply == "answered with key the saved key"


def test_updated_source_runs_on_the_next_chat(admin):
    with installed_function(admin, versioned_pipe("one")) as pipe_id:
        before = _pipe_reply(admin, pipe_id)
        updated = _update_function_source(admin, pipe_id, versioned_pipe("two"))
        after = _pipe_reply(admin, pipe_id)

    assert updated.status_code == 200, updated.text
    assert (before, after) == ("answered by version one", "answered by version two")


def test_source_that_does_not_compile_is_refused_and_the_stored_code_keeps_answering(admin):
    with installed_function(admin, versioned_pipe("one")) as pipe_id:
        _pipe_reply(admin, pipe_id)
        refused = _update_function_source(admin, pipe_id, UNCOMPILABLE_PIPE)
        with admin.client() as client:
            stored = client.get(f"/api/v1/functions/id/{pipe_id}").json()
        after = _pipe_reply(admin, pipe_id)

    assert refused.status_code == 400
    assert (stored["content"], stored["is_active"]) == (versioned_pipe("one"), True)
    assert after == "answered by version one"


def _declarations(code: str) -> dict[str, str]:
    """How each method of the plugin class is declared, `def` or `async def`."""
    plugin_class = next(node for node in ast.parse(code).body if isinstance(node, ast.ClassDef))
    return {
        node.name: "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        for node in plugin_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _assert_saved_as_async_def(stored: str, submitted: str, entry_points: set[str]) -> None:
    """The stored source is the submitted one with only its plain def entry points made async."""
    expected = {
        name: "async def" if name in entry_points else declared
        for name, declared in _declarations(submitted).items()
    }
    assert _declarations(stored) == expected, (
        f"the saved source should declare {expected}: {_declarations(stored)}"
    )
    assert stored.replace("async def", "def") == submitted.replace("async def", "def"), (
        f"saving changed more than the entry points' def:\n{stored}"
    )


def _assert_names_only(detail: str, named: list[str]) -> None:
    listed = detail.rsplit(":", 1)[-1].replace("]", "")
    listed_names = {name.strip() for name in listed.split(",")}
    assert "async def" in detail, f"the refusal does not say async def is needed: {detail!r}"
    assert listed_names == set(named), f"the refusal should name exactly {named}: {detail!r}"


def _stored_function(admin, function_id: str) -> dict:
    with admin.client() as client:
        stored = client.get(f"/api/v1/functions/id/{function_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()


def labelled(plugin_class: str, body: str) -> str:
    """A plugin class with a `label` valve, so a run shows whether the saved valves reached it."""
    header = f"""
    from pydantic import BaseModel

    class {plugin_class}:
        class Valves(BaseModel):
            label: str = "default label"

        def __init__(self):
            self.valves = self.Valves()
    """
    return source(header + textwrap.indent(textwrap.dedent(body), " " * 8))


SAVED_LABEL = "the saved label"

# kind: (source, the plain def entry points in it)
PLAIN_DEF_FUNCTIONS = {
    "pipe": (
        labelled(
            "Pipe",
            """
            def pipe(self, body):
                return f"answered by {self.valves.label}"
            """,
        ),
        {"pipe"},
    ),
    "manifold": (
        labelled(
            "Pipe",
            """
            def pipes(self):
                return [{"id": "one", "name": f"One by {self.valves.label}"}]

            async def pipe(self, body):
                return f"answered by {self.valves.label}"
            """,
        ),
        {"pipes"},
    ),
    "filter": (
        labelled(
            "Filter",
            """
            def _tagged(self, text):
                return f"{text} [{self.valves.label}]"

            def inlet(self, body):
                body["messages"][-1]["content"] = self._tagged(body["messages"][-1]["content"])
                return body

            async def outlet(self, body):
                return body

            def stream(self, event):
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if isinstance(content, str):
                        choice["delta"]["content"] = content.upper()
                return event
            """,
        ),
        {"inlet", "stream"},
    ),
    "action": (
        labelled(
            "Action",
            """
            def action(self, body):
                return {"done_by": self.valves.label}
            """,
        ),
        {"action"},
    ),
}


def _run_pipe(admin, function_id: str, upstream):
    return _pipe_reply(admin, function_id)


def _run_manifold(admin, function_id: str, upstream):
    with admin.client() as client:
        models = client.get("/api/models", params={"refresh": "true"})
    assert models.status_code == 200, models.text
    listed = {model["id"]: model["name"] for model in models.json()["data"]}
    model_id = f"{function_id}.one"
    return listed.get(model_id), _pipe_reply(admin, model_id)


def _run_filter(admin, function_id: str, upstream):
    prompt = f"tag me ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(reply.text(["quiet ", "answer"], match=answering))
    with admin.client() as client:
        _, message = ask(client, prompt)
    requests = _requests_answering(upstream, prompt)
    assert requests, f"the provider never received {prompt!r}"
    sent = reply.conversation(requests[0])[-1]["content"]
    return sent.replace(prompt, "<prompt>"), message["content"]


def _run_action(admin, function_id: str, upstream):
    body = {
        "model": MOCK_MODEL_ID,
        "chat_id": f"temporary:{uuid.uuid4()}",
        "id": str(uuid.uuid4()),
        "session_id": "harness",
        "messages": [{"role": "user", "content": "hi"}],
    }
    with admin.client() as client:
        ran = client.post(f"/api/chat/actions/{function_id}", json=body)
    assert ran.status_code == 200, f"the action did not run: {ran.text}"
    return ran.json()


# kind: (a run of the saved function, what it gives once the label valve is saved)
FUNCTION_RUNS = {
    "pipe": (_run_pipe, f"answered by {SAVED_LABEL}"),
    "manifold": (_run_manifold, (f"One by {SAVED_LABEL}", f"answered by {SAVED_LABEL}")),
    "filter": (_run_filter, (f"<prompt> [{SAVED_LABEL}]", "QUIET ANSWER")),
    "action": (_run_action, {"done_by": SAVED_LABEL}),
}


@pytest.mark.parametrize("kind", list(PLAIN_DEF_FUNCTIONS))
def test_a_function_with_plain_def_hooks_is_saved_as_async_def_and_runs_with_its_valves(
    admin, upstream, kind
):
    """Since dev 6a9c33768 a plain def hook is saved as async def; before it, it was refused."""
    code, entry_points = PLAIN_DEF_FUNCTIONS[kind]
    run, expected = FUNCTION_RUNS[kind]
    with installed_function(admin, code, is_global=kind == "filter") as function_id:
        stored = _stored_function(admin, function_id)
        _save_function_valves(admin, function_id, {"label": SAVED_LABEL})
        got = run(admin, function_id, upstream)

    _assert_saved_as_async_def(stored["content"], code, entry_points)
    assert got == expected, f"the saved {kind} gave {got!r}"


PLAIN_DEF_EVENT = labelled(
    "Event",
    """
    def event(self, event):
        if event["event"] == "feedback.created":
            seen = {"feedback": event["subject"]["id"], "seen_by": self.valves.label}
            request = urllib.request.Request(URL, data=json.dumps(seen).encode())
            urllib.request.urlopen(request, timeout=5).close()
    """,
)


def test_an_event_function_with_a_plain_def_hook_is_saved_as_async_def_and_runs(
    admin, user, listener
):
    listener.route("POST", "/seen", json_answer({}))
    setup = f"import json\nimport urllib.request\n\nURL = {listener.base_url + '/seen'!r}\n\n"
    code = setup + PLAIN_DEF_EVENT
    with installed_function(admin, code) as function_id:
        stored = _stored_function(admin, function_id)
        _save_function_valves(admin, function_id, {"label": SAVED_LABEL})
        with user.client() as client:
            rated = client.post(
                "/api/v1/evaluations/feedback",
                json={"type": "rating", "data": {"rating": 1, "model_id": MOCK_MODEL_ID}},
            )
        assert rated.status_code == 200, rated.text
        feedback_id = rated.json()["id"]

        def seen() -> list[dict]:
            received = [request.json() for request in listener.requests_to("/seen")]
            return [entry for entry in received if entry["feedback"] == feedback_id]

        deadline = time.monotonic() + 10
        while not seen() and time.monotonic() < deadline:
            time.sleep(0.05)

    _assert_saved_as_async_def(stored["content"], code, {"event"})
    assert seen() == [{"feedback": feedback_id, "seen_by": SAVED_LABEL}], (
        f"the event function saw {seen()}"
    )


# A plain def entry point that the plugin's own code calls stays plain def, so it is refused.
SELF_CALLED_SOURCES = {
    "tool": (
        "tools",
        source(
            """
            class Tools:
                def lookup(self, text: str) -> str:
                    \"\"\"Look a word up.\"\"\"
                    return text.upper()

                async def define(self, text: str) -> str:
                    \"\"\"Define a word.\"\"\"
                    return f"{text} means {self.lookup(text)}"
            """
        ),
        ["lookup"],
    ),
    "manifold": (
        "functions",
        source(
            """
            class Pipe:
                def pipes(self):
                    return [{"id": "one", "name": "One"}]

                async def pipe(self, body):
                    return f"one of {len(self.pipes())}"
            """
        ),
        ["pipes"],
    ),
}


@pytest.mark.parametrize("kind", list(SELF_CALLED_SOURCES))
def test_a_plain_def_entry_point_its_own_code_calls_is_refused_naming_it(admin, kind):
    route, code, named = SELF_CALLED_SOURCES[kind]
    plugin_id = f"plain_{uuid.uuid4().hex[:8]}"
    form = {"id": plugin_id, "name": plugin_id, "content": code, "meta": {"description": kind}}
    with admin.client() as client:
        refused = client.post(f"/api/v1/{route}/create", json=form)
        listed = client.get(f"/api/v1/{route}/list")
    assert listed.status_code == 200, listed.text

    assert refused.status_code == 400, f"the {kind} was saved: {refused.text}"
    _assert_names_only(refused.json()["detail"], named)
    assert plugin_id not in {entry["id"] for entry in listed.json()}, (
        f"the refused {kind} was stored"
    )


def test_a_refused_plain_def_update_leaves_the_stored_pipe_answering(admin):
    with installed_function(admin, versioned_pipe("one")) as pipe_id:
        _pipe_reply(admin, pipe_id)
        refused = _update_function_source(admin, pipe_id, SELF_CALLED_SOURCES["manifold"][1])
        stored = _stored_function(admin, pipe_id)
        after = _pipe_reply(admin, pipe_id)

    assert refused.status_code == 400, f"the plain def pipe was saved: {refused.text}"
    _assert_names_only(refused.json()["detail"], ["pipes"])
    assert (stored["content"], stored["is_active"]) == (versioned_pipe("one"), True)
    assert after == "answered by version one"


PLAIN_DEF_TIDE_TOOL = source(
    """
    from pydantic import BaseModel

    class Tools:
        class Valves(BaseModel):
            harbour: str = "default harbour"

        class UserValves(BaseModel):
            boat: str = "no boat"

        def __init__(self):
            self.valves = self.Valves()

        def _rounded(self, minutes):
            return minutes - minutes % 5

        def tide_mark(self, __user__: dict) -> str:
            \"\"\"Read the harbour's tide mark.\"\"\"
            boat = __user__["valves"].boat
            return f"high water at 12:{self._rounded(7):02d} in {self.valves.harbour} for {boat}"
    """
)


def test_a_tool_updated_to_plain_def_is_saved_as_async_def_and_runs_with_its_valves(
    admin, make_user, upstream
):
    chatter = make_user()
    with python_tool(admin, TIDE_TOOL, name="Tides") as tool_id:
        with admin.client() as client:
            updated = client.post(
                f"/api/v1/tools/id/{tool_id}/update",
                json={
                    "id": tool_id,
                    "name": "Tides",
                    "content": PLAIN_DEF_TIDE_TOOL,
                    "meta": {"description": "Tides"},
                },
            )
            assert updated.status_code == 200, f"the plain def tool was refused: {updated.text}"
            stored = client.get(f"/api/v1/tools/id/{tool_id}").json()
            harbour = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/update", json={"harbour": "the old harbour"}
            )
            assert harbour.status_code == 200, harbour.text
        with chatter.client() as client:
            boat = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/user/update", json={"boat": "the blue boat"}
            )
            assert boat.status_code == 200, boat.text
            _, offered, ran = _tide_turn(client, upstream, tool_id)

    _assert_saved_as_async_def(stored["content"], PLAIN_DEF_TIDE_TOOL, {"tide_mark"})
    assert stored["is_active"] is True
    assert "tide_mark" in offered, f"the updated tool is not offered: {sorted(offered)}"
    assert ran == ["high water at 12:05 in the old harbour for the blue boat"], (
        f"the updated tool returned {ran}"
    )


def _shared_tool(admin, reader, writer) -> str:
    tool_id = f"tool_{uuid.uuid4().hex[:8]}"
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with admin.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": "Valved tool",
                "content": VALVED_TOOL,
                "meta": {"description": "valved tool"},
                "access_grants": grants,
            },
        )
    assert created.status_code == 200, created.text
    return tool_id


@pytest.fixture
def valved_tool(admin, make_user):
    reader, writer, stranger = make_user(), make_user(), make_user()
    tool_id = _shared_tool(admin, reader, writer)
    yield tool_id, reader, writer, stranger
    with admin.client() as client:
        client.delete(f"/api/v1/tools/id/{tool_id}/delete")


def test_anyone_who_can_read_a_tool_keeps_their_own_user_valves(valved_tool):
    tool_id, reader, writer, stranger = valved_tool
    base = f"/api/v1/tools/id/{tool_id}/valves/user"
    stored = {}
    for account, nickname in ((reader, "reader"), (writer, "writer")):
        with account.client() as client:
            spec = client.get(f"{base}/spec")
            saved = client.post(f"{base}/update", json={"nickname": nickname})
            assert spec.status_code == 200, spec.text
            assert "nickname" in spec.json()["properties"]
            assert saved.status_code == 200, saved.text
            stored[nickname] = client.get(base).json()
    with stranger.client() as client:
        refused = client.post(f"{base}/update", json={"nickname": "stranger"})

    assert stored == {"reader": {"nickname": "reader"}, "writer": {"nickname": "writer"}}
    assert refused.status_code == 401


def test_a_reader_cannot_see_or_change_a_tools_admin_valves(admin, valved_tool):
    tool_id, reader, _, _ = valved_tool
    base = f"/api/v1/tools/id/{tool_id}/valves"
    with admin.client() as client:
        client.post(f"{base}/update", json={"api_key": "sk-admin"}).raise_for_status()
    with reader.client() as client:
        read = client.get(base)
        spec = client.get(f"{base}/spec")
        update = client.post(f"{base}/update", json={"api_key": "sk-reader"})
    with admin.client() as client:
        stored = client.get(base).json()

    assert (read.status_code, spec.status_code) == (401, 401)
    assert "sk-admin" not in read.text
    assert update.status_code in (400, 401, 403)
    assert stored == {"api_key": "sk-admin"}


def test_a_writer_reads_and_changes_a_tools_admin_valves(admin, valved_tool):
    tool_id, _, writer, _ = valved_tool
    base = f"/api/v1/tools/id/{tool_id}/valves"
    with writer.client() as client:
        spec = client.get(f"{base}/spec")
        update = client.post(f"{base}/update", json={"api_key": "sk-writer"})
        read = client.get(base)
    with admin.client() as client:
        stored = client.get(base).json()

    assert spec.status_code == 200, spec.text
    assert "api_key" in spec.json()["properties"]
    assert update.status_code == 200, update.text
    assert read.json() == stored == {"api_key": "sk-writer"}


TIDE_MARK = "high water at 12:04"
TIDE_TOOL = source(
    f"""
    class Tools:
        async def tide_mark(self) -> str:
            \"\"\"Read the harbour's tide mark.\"\"\"
            return "{TIDE_MARK}"
    """
)


def _switch(actor, tool_id: str, *, to: bool) -> None:
    with actor.client() as client:
        switched = client.post(f"/api/v1/tools/id/{tool_id}/toggle")
    assert switched.status_code == 200, f"switching the tool failed: {switched.text}"
    assert switched.json()["is_active"] is to, f"the switch left the tool at {switched.json()}"


def _picker(client) -> set[str]:
    """The tool ids the chat's tool picker offers this account."""
    listed = client.get("/api/v1/tools/")
    assert listed.status_code == 200, listed.text
    return {tool["id"] for tool in listed.json()}


def _requests_answering(upstream, prompt: str) -> list[dict]:
    answering = reply.answering(prompt)
    return [request for request in upstream.chat_requests() if answering(request)]


def _offered(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def _tool_results(request: dict) -> list[str]:
    """What the tool calls answering the latest user message returned; earlier turns excluded."""
    messages = reply.conversation(request)
    last_user = max(index for index, entry in enumerate(messages) if entry["role"] == "user")
    return [str(entry["content"]) for entry in messages[last_user:] if entry["role"] == "tool"]


def _tide_turn(client, upstream, tool_id: str, after=None):
    """One message with the tool selected, to which the model calls it whether offered or not.

    Returns the turn, the tool names the model was offered and what the tool calls returned.
    """
    prompt = f"read the tide ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call("tide_mark", {}, match=answering), reply.text("done", match=answering)
    )
    follow_on = {"chat_id": after.chat_id, "parent_id": after.assistant_message_id} if after else {}
    turn, _ = ask(client, prompt, tool_ids=[tool_id], **follow_on)
    requests = _requests_answering(upstream, prompt)
    assert requests, f"the provider never received {prompt!r}"
    return turn, _offered(requests[0]), _tool_results(requests[-1])


def test_a_switched_off_tool_is_withheld_from_a_chat_that_had_it_until_switched_on(
    admin, make_user, upstream
):
    chatter = make_user()
    with python_tool(admin, TIDE_TOOL, name="Tides") as tool_id, chatter.client() as client:
        turn, offered_on, ran_on = _tide_turn(client, upstream, tool_id)
        _switch(admin, tool_id, to=False)
        picker_off = _picker(client)
        turn, offered_off, ran_off = _tide_turn(client, upstream, tool_id, after=turn)
        _switch(admin, tool_id, to=True)
        picker_back = _picker(client)
        _, offered_back, ran_back = _tide_turn(client, upstream, tool_id, after=turn)

    assert "tide_mark" in offered_on, f"the selected tool was not offered: {sorted(offered_on)}"
    assert any(TIDE_MARK in result for result in ran_on), f"the tool returned {ran_on}"
    assert tool_id not in picker_off, "the switched-off tool is still in the chat's tool picker"
    assert "tide_mark" not in offered_off, (
        f"the switched-off tool was still offered to the model: {sorted(offered_off)}"
    )
    assert not any(TIDE_MARK in result for result in ran_off), (
        f"the switched-off tool still ran when the model called it: {ran_off}"
    )
    assert tool_id in picker_back, "the tool switched back on is missing from the tool picker"
    assert "tide_mark" in offered_back, (
        f"the tool switched back on was not offered: {sorted(offered_back)}"
    )
    assert any(TIDE_MARK in result for result in ran_back), (
        f"the tool switched back on returned {ran_back}"
    )


def _wait_for_request(upstream, prompt: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not _requests_answering(upstream, prompt):
        assert time.monotonic() < deadline, f"the provider never received {prompt!r}"
        time.sleep(0.05)


def test_a_tool_switched_off_while_a_reply_is_under_way_does_not_run(admin, make_user, upstream):
    chatter = make_user()
    prompt = f"read the tide ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    # the model asks for the tool only after it has been switched off
    released = threading.Event()
    upstream.queue(
        reply.tool_call("tide_mark", {}, hold=released, match=answering),
        reply.text("done", match=answering),
    )
    with python_tool(admin, TIDE_TOOL, name="Tides") as tool_id, chatter.client() as client:
        try:
            turn = send_message(client, prompt, tool_ids=[tool_id])
            _wait_for_request(upstream, prompt)
            _switch(admin, tool_id, to=False)
        finally:
            released.set()
        wait_for_reply(client, turn)

    requests = _requests_answering(upstream, prompt)
    offered, results = _offered(requests[0]), _tool_results(requests[-1])
    assert "tide_mark" in offered, f"the tool was not offered while on: {sorted(offered)}"
    assert len(requests) == 2 and results, (
        f"the reply did not go on after the call; the provider got {len(requests)} requests"
    )
    assert not any(TIDE_MARK in result for result in results), (
        f"the tool switched off mid-reply still ran: {results}"
    )


def _switchable_tool() -> dict:
    return {
        "id": f"tool_{uuid.uuid4().hex[:8]}",
        "name": "Tides",
        "content": TIDE_TOOL,
        "meta": {"description": "switched on and off"},
    }


SWITCHABLE_TOOL = Shareable(
    create_path="/api/v1/tools/create",
    create_body=_switchable_tool,
    access_path="/api/v1/tools/id/{id}/access/update",
    owner_permissions={"workspace": {"tools": True}},
)


def _is_on(client, fields: dict) -> bool:
    stored = client.get(f"/api/v1/tools/id/{fields['id']}")
    assert stored.status_code == 200, stored.text
    return stored.json()["is_active"]


def test_only_accounts_that_may_edit_a_tool_can_switch_it(admin, make_user):
    accounts = cast(SWITCHABLE_TOOL, admin, make_user)

    answered = attempts(accounts, "POST", "/api/v1/tools/id/{id}/toggle", look=_is_on)

    states = {role: (attempt.before, attempt.after) for role, attempt in answered.items()}
    assert states == {
        "owner": (True, False),
        "stranger": (True, True),
        "reader": (True, True),
        "writer": (True, False),
        "admin": (True, False),
    }, f"switching a tool on and off, as (before, after) per account: {states}"
    refused = {role: answered[role].status for role in ("stranger", "reader")}
    assert all(status in (401, 403) for status in refused.values()), f"refusals: {refused}"


@pytest.mark.slow
def test_plugins_that_fail_to_load_after_restart_auto_disable_with_sanitized_400(
    instance_with, tmp_path: Path
):
    """Since 0.14.0 (2a01914ff, 9f42251b3), a stored tool or function that fails to load on a
    later request is switched off (`is_active: False`) and returns a sanitized HTTP 400 without
    leaking the raw exception text from the plugin's code, while logging the full error."""
    launched = instance_with({})
    launched_admin = admin_of(launched)
    tool_gate = tmp_path / "tool_gate.txt"
    func_gate = tmp_path / "func_gate.txt"
    tool_gate.write_text("ready")
    func_gate.write_text("ready")

    gated_tool = source(
        f"""
        import os
        from pydantic import BaseModel

        class Tools:
            class Valves(BaseModel):
                token: str = "default"

            def __init__(self):
                if not os.path.exists({str(tool_gate)!r}):
                    raise RuntimeError("PRIVATE-TOOL-SECRET-4242")
                self.valves = self.Valves()

            async def ping(self) -> str:
                \"\"\"Answer pong.\"\"\"
                return "pong"
        """
    )
    gated_pipe = source(
        f"""
        import os
        from pydantic import BaseModel

        class Pipe:
            class Valves(BaseModel):
                label: str = "ready"

            def __init__(self):
                if not os.path.exists({str(func_gate)!r}):
                    raise RuntimeError("PRIVATE-FUNC-SECRET-9999")
                self.valves = self.Valves()

            async def pipe(self, body):
                return f"answered by {{self.valves.label}}"
        """
    )

    with (
        python_tool(launched_admin, gated_tool, name="Gated tool") as tool_id,
        installed_function(launched_admin, gated_pipe) as pipe_id,
    ):
        tool_gate.unlink()
        func_gate.unlink()
        launched.restart()

        offset = launched.log_size()
        with launched_admin.client() as client:
            tool_resp = client.get(f"/api/v1/tools/id/{tool_id}/valves/spec")
            tool_stored = client.get(f"/api/v1/tools/id/{tool_id}")
            func_resp = client.get(f"/api/v1/functions/id/{pipe_id}/valves/spec")
            func_stored = client.get(f"/api/v1/functions/id/{pipe_id}")

        assert tool_stored.status_code == 200, tool_stored.text
        assert func_stored.status_code == 200, func_stored.text

        assert tool_resp.status_code == 400, (
            f"broken tool returned {tool_resp.status_code}: {tool_resp.text}"
        )
        assert tool_resp.json().get("detail") == f"Tool failed to load: {tool_id}", (
            f"broken tool detail was {tool_resp.text}"
        )
        assert "PRIVATE-TOOL-SECRET-4242" not in tool_resp.text, (
            f"raw tool exception leaked in HTTP 400: {tool_resp.text}"
        )
        assert tool_stored.json()["is_active"] is False, (
            f"broken tool was not auto-disabled: {tool_stored.json()}"
        )

        assert func_resp.status_code == 400, (
            f"broken function returned {func_resp.status_code}: {func_resp.text}"
        )
        assert func_resp.json().get("detail") == f"Function failed to load: {pipe_id}", (
            f"broken function detail was {func_resp.text}"
        )
        assert "PRIVATE-FUNC-SECRET-9999" not in func_resp.text, (
            f"raw function exception leaked in HTTP 400: {func_resp.text}"
        )
        assert func_stored.json()["is_active"] is False, (
            f"broken function was not auto-disabled: {func_stored.json()}"
        )

        logs = launched.log_since(offset)
        assert "PRIVATE-TOOL-SECRET-4242" in logs, "tool load exception was not logged"
        assert "PRIVATE-FUNC-SECRET-9999" in logs, "function load exception was not logged"

        # Once the cause is fixed and the plugins are switched back on, both load cleanly again.
        tool_gate.write_text("ready")
        func_gate.write_text("ready")
        with launched_admin.client() as client:
            assert client.post(f"/api/v1/tools/id/{tool_id}/toggle").status_code == 200
            assert client.post(f"/api/v1/functions/id/{pipe_id}/toggle").status_code == 200
            assert client.get(f"/api/v1/tools/id/{tool_id}/valves/spec").status_code == 200
            assert client.get(f"/api/v1/functions/id/{pipe_id}/valves/spec").status_code == 200
        assert _pipe_reply(launched_admin, pipe_id) == "answered by ready"


@pytest.mark.slow
def test_function_sync_accepts_payloads_without_timestamps_and_preserves_created_at(instance_with):
    """Since 0.14.0 (836a434dc, #35244), `POST /api/v1/functions/sync` accepts entries without
    `created_at` or `updated_at`, dating new functions and keeping an existing function's original
    `created_at`, while continuing to accept exported payloads that include both."""
    launched = instance_with({})
    launched_admin = admin_of(launched)
    fresh_id = f"sync_fresh_{uuid.uuid4().hex[:8]}"
    existing_id = f"sync_kept_{uuid.uuid4().hex[:8]}"
    original_created_at = 1_700_000_000

    try:
        before_first = int(time.time())
        with launched_admin.client() as client:
            first_sync = client.post(
                "/api/v1/functions/sync",
                json={
                    "functions": [
                        {
                            "id": fresh_id,
                            "name": "Fresh synced pipe",
                            "type": "pipe",
                            "content": LABELLING_PIPE,
                            "meta": {"description": "synced without timestamps"},
                            "valves": {"label": "synced one"},
                            "is_active": True,
                            "is_global": False,
                        },
                        {
                            "id": existing_id,
                            "name": "Existing synced pipe",
                            "type": "pipe",
                            "content": versioned_pipe("one"),
                            "meta": {"description": "seeded with older created_at"},
                            "is_active": True,
                            "is_global": False,
                            "created_at": original_created_at,
                            "updated_at": original_created_at,
                        },
                    ]
                },
            )
        after_first = int(time.time())
        assert first_sync.status_code == 200, f"sync without timestamps failed: {first_sync.text}"
        by_id = {entry["id"]: entry for entry in first_sync.json()}
        assert before_first <= by_id[fresh_id]["created_at"] <= after_first, (
            f"new synced function got unexpected created_at: {by_id[fresh_id]}"
        )
        assert before_first <= by_id[fresh_id]["updated_at"] <= after_first, (
            f"new synced function got unexpected updated_at: {by_id[fresh_id]}"
        )
        assert by_id[existing_id]["created_at"] == original_created_at
        assert _pipe_reply(launched_admin, fresh_id) == "answered by synced one"

        # Updating both without timestamps preserves each function's original created_at.
        before_second = int(time.time())
        with launched_admin.client() as client:
            second_sync = client.post(
                "/api/v1/functions/sync",
                json={
                    "functions": [
                        {
                            "id": fresh_id,
                            "name": "Fresh synced pipe",
                            "type": "pipe",
                            "content": LABELLING_PIPE,
                            "meta": {"description": "updated without timestamps"},
                            "valves": {"label": "synced two"},
                            "is_active": True,
                            "is_global": False,
                        },
                        {
                            "id": existing_id,
                            "name": "Existing synced pipe",
                            "type": "pipe",
                            "content": versioned_pipe("two"),
                            "meta": {"description": "updated without timestamps"},
                            "is_active": True,
                            "is_global": False,
                        },
                    ]
                },
            )
        assert second_sync.status_code == 200, f"second sync failed: {second_sync.text}"
        updated_by_id = {entry["id"]: entry for entry in second_sync.json()}
        assert updated_by_id[fresh_id]["created_at"] == by_id[fresh_id]["created_at"], (
            f"fresh function lost its created_at: {updated_by_id[fresh_id]}"
        )
        assert updated_by_id[existing_id]["created_at"] == original_created_at, (
            f"existing function lost its original created_at: {updated_by_id[existing_id]}"
        )
        assert updated_by_id[existing_id]["updated_at"] >= before_second
        assert _pipe_reply(launched_admin, fresh_id) == "answered by synced two"
        assert _pipe_reply(launched_admin, existing_id) == "answered by version two"

        # Exported payloads with explicit timestamps continue to sync cleanly.
        with launched_admin.client() as client:
            exported = client.get("/api/v1/functions/export", params={"include_valves": "true"})
            assert exported.status_code == 200, exported.text
            re_synced = client.post("/api/v1/functions/sync", json={"functions": exported.json()})
        assert re_synced.status_code == 200, f"re-syncing exported payload failed: {re_synced.text}"
        re_by_id = {entry["id"]: entry for entry in re_synced.json()}
        assert re_by_id[existing_id]["created_at"] == original_created_at
    finally:
        with launched_admin.client() as client:
            client.post("/api/v1/functions/sync", json={"functions": []})
