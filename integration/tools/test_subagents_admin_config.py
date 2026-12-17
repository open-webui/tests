"""Journey: the sub-agent settings decide what the model is offered and how a sub-agent runs.

The delegation tool (and the timer that shares its switch) is offered to an ordinary account only
while sub-agents are on, and not to a model whose Sub-agents tick is off, whether the tick sits on
the model or in the models' default settings. Once on, the saved settings shape each sub-agent:
the saved system prompt follows the parent's own system message on the next line (the built-in
prompt when it is empty) and names the lead's chat, the max output cuts a long answer short
before it reaches the parent, and the max iterations stops a sub-agent that keeps calling tools.

Since dev 8522af2d6 a chat's sub-agent reports back after the reply that delegated has ended, as a
message of its own to the lead model, so the tests wait for that report and read the answer from
it; since then the sub-agent's system prompt also ends with the id of the lead's chat, which it
messages with `send_message`.

Since #34040 (2c8fa823f) the Sub-agents switch under Features in the user permissions decides who
gets them: with it off in the default permissions an ordinary account is offered neither the
delegation tool nor the timer, a group that switches it on gives them back to its members, an
admin keeps them, and USER_PERMISSIONS_FEATURES_SUBAGENTS=false starts an instance with it off.

Since `cb2e77918` (0.14.0), `SUBAGENTS_MODEL_IDS` sets the default models sub-agents may run on
when a model does not configure its own `meta.subagents.model_ids`: the admin setting saves,
reloads and clears, the environment variable seeds it on boot, listed models the account may read
are offered and allowed while unlisted or unreadable models are refused, omitting `model_id` falls
back to the current chat model, and a model's own list overrides the global one. Since 5180e81407
(0.14.1) a `model_id` sent while the setting is empty, and so not offered, is refused as an
argument the tool does not take, where it was dropped before, and the retry without it runs on
the current model.

From de73bb830 the sub-agent tests were red: a chat request whose reply message was already
stored in the chat, the way sub-agents prepare their reply, was refused with 409
(open-webui/open-webui#32066, fixed by 641c82df1).

Discriminates: passes on dev 79d376a1f; in a backend copy that offers the delegation tool whatever
the setting says, or whatever the model's tick says, or that ignores the default settings' tick,
the availability tests fail, and with the system prompt, the output cap or the iteration cap
replaced by a constant the matching test fails. The permission tests pass on dev 485103cde;
in a backend copy whose tool gate skips the subagents permission the default-off and env tests
fail, and in one whose permission check ignores groups the group test fails. The
`SUBAGENTS_MODEL_IDS` tests pass on dev c4588285f; reverting `cb2e77918` in a backend copy fails
the config roundtrip, env seeding and global-allowlist tests, and reversing the precedence in
`get_subagent_models` so the global list wins over `meta.subagents.model_ids` fails the
model-override test. The model-override test passes on dev ee4b7d5e0 and fails on 13c37e7fc8, the
commit before 5180e81407, which drops the hidden `model_id` instead of refusing it.
"""

from __future__ import annotations

import contextlib
import json
import uuid
from typing import Iterator

import pytest

from harness import backends
from harness import upstream as reply
from harness.access import make_group
from harness.actors import admin_of, create_user
from harness.chat import ask
from harness.python_tools import EVERYONE_READS
from harness.subagents import delegated, report_content, report_of, wait_for_report
from harness.tool_calls import offered_tools
from harness.upstream import MOCK_MODEL_ID, Reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
MODELS_CONFIG = ("/api/v1/configs/models", "/api/v1/configs/models")
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
DELEGATION = {"delegate_task", "timer"}
PARENT_PROMPT = "You are the harbour master."
# the chat's system prompt, sent the way the web UI sends it
PARENT_SYSTEM = [{"role": "system", "content": PARENT_PROMPT}]
# worded "sub-agent" before dev ac43aee1b
BUILT_IN_PROMPT = "You are a subagent working on a specific task"


def _configure(admin, **settings) -> None:
    with admin.client() as client:
        current = client.get(SUBAGENTS[0]).json()
        saved = client.post(SUBAGENTS[1], json={**current, **settings})
    assert saved.status_code == 200, saved.text


@pytest.fixture
def sub_agents_on(preserve, admin):
    preserve(SUBAGENTS)
    _configure(admin, ENABLE_SUBAGENTS=True)


@pytest.fixture
def helper_model(admin) -> Iterator[str]:
    """A model every account may use, whose builtin tools are left as they come."""
    model_id = f"helper-{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": model_id,
                "meta": {"builtinTools": {"subagents": False}},
                "params": {},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        yield model_id
        client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_an_ordinary_account_is_offered_delegation_while_sub_agents_are_on(
    sub_agents_on, make_user, upstream
):
    with make_user().client() as client:
        offered = offered_tools(client, upstream)

    assert DELEGATION <= offered


def test_an_ordinary_account_is_offered_no_delegation_while_sub_agents_are_off(
    preserve, admin, make_user, upstream
):
    preserve(SUBAGENTS)
    _configure(admin, ENABLE_SUBAGENTS=False)
    with make_user().client() as client:
        offered = offered_tools(client, upstream)

    assert offered, "the model was offered no tools at all, so this shows nothing"
    assert not DELEGATION & offered


def test_a_model_with_sub_agents_unticked_is_offered_no_delegation(
    sub_agents_on, helper_model, make_user, upstream
):
    with make_user().client() as client:
        without = offered_tools(client, upstream, model=helper_model)
        plain = offered_tools(client, upstream)

    assert without, "the model was offered no tools at all, so this shows nothing"
    assert not DELEGATION & without
    assert DELEGATION <= plain


@pytest.fixture
def sub_agents_withheld_by_default(sub_agents_on, preserve, admin) -> None:
    """Sub-agents on for the instance, the Sub-agents permission off in the defaults."""
    preserve("permissions")
    with admin.client() as client:
        current = client.get(DEFAULT_PERMISSIONS).json()
        features = {**current["features"], "subagents": False}
        saved = client.post(DEFAULT_PERMISSIONS, json={**current, "features": features})
    assert saved.status_code == 200, saved.text


def test_an_account_without_the_sub_agents_permission_is_offered_no_delegation(
    sub_agents_withheld_by_default, make_user, upstream
):
    with make_user().client() as client:
        offered = offered_tools(client, upstream)

    assert offered, "the model was offered no tools at all, so this shows nothing"
    assert not DELEGATION & offered, f"an account without the permission was offered {offered}"


def test_a_group_with_the_sub_agents_permission_gives_delegation_back(
    sub_agents_withheld_by_default, admin, make_user, upstream
):
    member = make_user()
    group_id = make_group(admin, [member], {"features": {"subagents": True}})
    try:
        with member.client() as client:
            offered = offered_tools(client, upstream)
    finally:
        with admin.client() as client:
            client.delete(f"/api/v1/groups/id/{group_id}/delete")

    assert DELEGATION <= offered, f"a member of a group allowed sub-agents was offered {offered}"


def test_an_admin_keeps_delegation_without_the_sub_agents_permission(
    sub_agents_withheld_by_default, make_user, upstream
):
    with make_user(role="admin").client() as client:
        offered = offered_tools(client, upstream)

    assert DELEGATION <= offered, f"an admin was offered {offered}"


@pytest.mark.slow
def test_the_environment_can_start_the_sub_agents_permission_off(instance_with):
    launched = instance_with(
        {"ENABLE_SUBAGENTS": "true", "USER_PERMISSIONS_FEATURES_SUBAGENTS": "false"}
    )
    account = create_user(launched)
    with account.client() as client:
        permissions = client.get("/api/v1/users/permissions").json()
        offered = offered_tools(client, launched.upstream)

    assert permissions["features"]["subagents"] is False, permissions["features"]
    assert offered, "the model was offered no tools at all, so this shows nothing"
    assert not DELEGATION & offered, f"an account without the permission was offered {offered}"


@pytest.fixture
def default_settings_unticked(admin) -> Iterator[None]:
    """The models' default settings with Sub-agents unticked, put back afterwards."""
    with admin.client() as client:
        original = client.get(MODELS_CONFIG[0]).json()
        metadata = original["DEFAULT_MODEL_METADATA"] or {}
        untick = {"builtinTools": {**metadata.get("builtinTools", {}), "subagents": False}}
        changed = {**original, "DEFAULT_MODEL_METADATA": {**metadata, **untick}}
        assert client.post(MODELS_CONFIG[1], json=changed).status_code == 200
        # the next page load rebuilds the model list the chat reads
        client.get("/api/models").raise_for_status()
        yield
        assert client.post(MODELS_CONFIG[1], json=original).status_code == 200
        client.get("/api/models").raise_for_status()


def test_sub_agents_unticked_in_the_default_model_settings_withdraws_delegation_everywhere(
    sub_agents_on, default_settings_unticked, make_user, upstream
):
    with make_user().client() as client:
        offered = offered_tools(client, upstream)

    assert offered, "the model was offered no tools at all, so this shows nothing"
    assert not DELEGATION & offered


def _delegation(task: str) -> Reply:
    return reply.tool_call("delegate_task", {"task": task})


def _sub_agent_requests(upstream, task: str) -> list[dict]:
    return [request for request in upstream.chat_requests() if delegated(task)(request)]


def _reported_result(upstream, task: str) -> str:
    """The sub-agent's answer as its report hands it to the lead model."""
    report = report_content(wait_for_report(upstream, task))
    _, marker, result = report.partition("--- RESULT ---\n")
    assert marker, f"the report carries no result: {report}"
    return result


def _system_messages(request: dict) -> list[str]:
    return [entry["content"] for entry in request["messages"] if entry["role"] == "system"]


def test_the_saved_system_prompt_follows_the_parents_own_in_a_sub_agent(
    sub_agents_on, admin, make_user, upstream
):
    saved_prompt = f"Reply in one line, batch {uuid.uuid4().hex[:6]}."
    _configure(admin, SUBAGENTS_SYSTEM_PROMPT=saved_prompt)
    task = f"count the boats {uuid.uuid4().hex[:6]}"
    upstream.queue(
        _delegation(task),
        reply.text("Three boats.", match=delegated(task)),
        reply.text("The helper counted three."),
    )
    with make_user().client() as client:
        turn, _ = ask(client, "how many boats are in?", history=PARENT_SYSTEM)
    wait_for_report(upstream, task)

    [sub_agent] = _sub_agent_requests(upstream, task)
    [system] = _system_messages(sub_agent)
    # skills other tests shared with everyone are listed after the prompt
    prompt, _, _ = system.partition("\n<available_skills>")
    own, _, lead = prompt.partition("\n\n")
    assert own == f"{PARENT_PROMPT}\n{saved_prompt}"
    assert turn.chat_id in lead, f"the sub-agent was not told the lead's chat: {prompt}"


def test_an_empty_system_prompt_gives_the_sub_agent_the_built_in_one(
    sub_agents_on, admin, make_user, upstream
):
    _configure(admin, SUBAGENTS_SYSTEM_PROMPT="")
    task = f"count the buoys {uuid.uuid4().hex[:6]}"
    upstream.queue(
        _delegation(task),
        reply.text("Four buoys.", match=delegated(task)),
        reply.text("The helper counted four."),
    )
    with make_user().client() as client:
        ask(client, "how many buoys are out?", history=PARENT_SYSTEM)
    wait_for_report(upstream, task)

    [sub_agent] = _sub_agent_requests(upstream, task)
    [system] = _system_messages(sub_agent)
    assert system.startswith(f"{PARENT_PROMPT}\n{BUILT_IN_PROMPT}"), (
        f"empty SUBAGENTS_SYSTEM_PROMPT did not use the built-in prompt: {system}"
    )


def test_the_max_output_cuts_a_long_answer_before_it_reaches_the_parent(
    sub_agents_on, admin, make_user, upstream
):
    _configure(admin, SUBAGENTS_MAX_OUTPUT=1000)
    task = f"write the harbour log {uuid.uuid4().hex[:6]}"
    upstream.queue(
        _delegation(task),
        reply.text("L" * 1500, match=delegated(task)),
        reply.text("The log is in."),
    )
    with make_user().client() as client:
        ask(client, "have the log written")

    assert _reported_result(upstream, task) == f"{'L' * 1000}\n\n[output truncated]"


def test_an_answer_within_the_max_output_reaches_the_parent_whole(
    sub_agents_on, admin, make_user, upstream
):
    _configure(admin, SUBAGENTS_MAX_OUTPUT=1000)
    task = f"write the short log {uuid.uuid4().hex[:6]}"
    # exactly at the limit: a cut at `>=` would shorten it
    upstream.queue(
        _delegation(task),
        reply.text("L" * 1000, match=delegated(task)),
        reply.text("The log is in."),
    )
    with make_user().client() as client:
        ask(client, "have the short log written")

    assert _reported_result(upstream, task) == "L" * 1000


def test_the_max_iterations_stops_a_sub_agent_that_keeps_calling_tools(
    sub_agents_on, admin, make_user, upstream
):
    _configure(admin, SUBAGENTS_MAX_ITERATIONS=2)
    task = f"watch the tide {uuid.uuid4().hex[:6]}"
    looping = [
        reply.tool_call("get_current_timestamp", {}, call_id=f"call_{n}", match=delegated(task))
        for n in range(5)
    ]
    upstream.queue(_delegation(task), *looping, reply.text("The helper gave up."))
    with make_user().client() as client:
        ask(client, "have someone watch the tide")

    report = report_content(wait_for_report(upstream, task))
    assert len(_sub_agent_requests(upstream, task)) == 3
    # worded "Tool-call limit reached (2 iterations)" before dev d87837372
    assert "Status: error" in report and report.endswith("Tool-call iteration limit reached."), (
        report
    )


def test_a_larger_max_iterations_lets_the_sub_agent_finish(
    sub_agents_on, admin, make_user, upstream
):
    _configure(admin, SUBAGENTS_MAX_ITERATIONS=5)
    task = f"read the tide gauge {uuid.uuid4().hex[:6]}"
    upstream.queue(
        _delegation(task),
        *[
            reply.tool_call("get_current_timestamp", {}, call_id=f"call_{n}", match=delegated(task))
            for n in range(3)
        ],
        reply.text("The tide is rising.", match=delegated(task)),
        reply.text("The helper reports a rising tide."),
    )
    with make_user().client() as client:
        ask(client, "have someone read the gauge")

    assert _reported_result(upstream, task) == "The tide is rising."
    assert len(_sub_agent_requests(upstream, task)) == 4


# --- cb2e77918: global sub-agent allowed models (SUBAGENTS_MODEL_IDS) --------------------


@contextlib.contextmanager
def _provider_model(admin, upstream, *, shared: bool, model_id: str | None = None) -> Iterator[str]:
    """One more model on the scripted provider, readable by every account only when `shared`."""
    created_id = model_id or f"helper-{uuid.uuid4().hex[:8]}"
    upstream.models.append(created_id)
    with admin.client() as client:
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        if shared:
            published = client.post(
                "/api/v1/models/model/access/update",
                json={"id": created_id, "name": created_id, "access_grants": [EVERYONE_READS]},
            )
            assert published.status_code == 200, published.text
            # rebuild app.state.MODELS so the new DB row's info attaches, as a page load does
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        try:
            yield created_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": created_id})
            upstream.models.remove(created_id)
            client.get("/api/models", params={"refresh": "true"})


@contextlib.contextmanager
def _preset_model(admin, *, meta: dict) -> Iterator[str]:
    model_id = f"lead-{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": model_id,
                "meta": meta,
                "params": {},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        try:
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})
            client.get("/api/models", params={"refresh": "true"})


def _delegation_properties(request: dict) -> dict:
    [tool] = [t["function"] for t in request["tools"] if t["function"]["name"] == "delegate_task"]
    return tool["parameters"]["properties"]


def _tool_result(request: dict) -> str:
    results = [m["content"] for m in reply.conversation(request) if m["role"] == "tool"]
    assert results, f"no tool result reached the model: {request}"
    return results[-1]


def _stored_subagent_chats(instance, parent_chat_id: str) -> list[dict]:
    rows = backends.read_rows(
        instance,
        "SELECT CAST(chat AS TEXT) AS chat, CAST(meta AS TEXT) AS meta FROM chat "
        "WHERE CAST(meta AS TEXT) LIKE '%subagent%'",
    )
    return [
        json.loads(row["chat"])
        for row in rows
        if json.loads(row["meta"]).get("parent_chat_id") == parent_chat_id
    ]


def test_sub_agent_models_setting_saves_reloads_and_clears(admin, make_user, preserve):
    preserve(SUBAGENTS)
    chosen = [f"model-a-{uuid.uuid4().hex[:6]}", f"model-b-{uuid.uuid4().hex[:6]}"]

    with admin.client() as client:
        initial = client.get(SUBAGENTS[0])
        assert initial.status_code == 200, initial.text
        base = initial.json()
        assert "SUBAGENTS_MODEL_IDS" in base, base

        saved = client.post(SUBAGENTS[1], json={**base, "SUBAGENTS_MODEL_IDS": chosen})
        assert saved.status_code == 200, saved.text
        assert saved.json()["SUBAGENTS_MODEL_IDS"] == chosen

        reloaded = client.get(SUBAGENTS[0])
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json()["SUBAGENTS_MODEL_IDS"] == chosen

        cleared = client.post(SUBAGENTS[1], json={**base, "SUBAGENTS_MODEL_IDS": []})
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["SUBAGENTS_MODEL_IDS"] == []
        assert client.get(SUBAGENTS[0]).json()["SUBAGENTS_MODEL_IDS"] == []

    with make_user().client() as user_client:
        assert user_client.get(SUBAGENTS[0]).status_code in (401, 403)
        assert user_client.post(
            SUBAGENTS[1], json={**base, "SUBAGENTS_MODEL_IDS": chosen}
        ).status_code in (
            401,
            403,
        )


@pytest.mark.slow
def test_the_environment_can_seed_sub_agent_models(instance_with):
    seeded = "seeded-helper"
    launched = instance_with(
        {
            "ENABLE_SUBAGENTS": "true",
            "SUBAGENTS_MODEL_IDS": f" {seeded} , , seeded-missing ",
        }
    )
    launched_admin = admin_of(launched)
    person = create_user(launched)

    with launched_admin.client() as client:
        config = client.get(SUBAGENTS[0])
        assert config.status_code == 200, config.text
        assert config.json()["SUBAGENTS_MODEL_IDS"] == [seeded, "seeded-missing"], config.json()

    prompt = f"check seeded subagent models {uuid.uuid4().hex[:6]}"
    with _provider_model(launched_admin, launched.upstream, shared=True, model_id=seeded):
        launched.upstream.queue(reply.text("checked", match=reply.answering(prompt)))
        with person.client() as chat:
            ask(chat, prompt)

    [parent] = [r for r in launched.upstream.chat_requests() if reply.answering(prompt)(r)]
    properties = _delegation_properties(parent)
    assert properties.get("model_id", {}).get("enum") == [seeded], (
        f"env-seeded SUBAGENTS_MODEL_IDS did not reach delegate_task: {properties}"
    )


def test_global_sub_agent_models_allow_listed_readable_models_refuse_others_and_default_to_current(
    sub_agents_on, admin, instance, make_user, upstream
):
    with (
        _provider_model(admin, upstream, shared=True) as allowed,
        _provider_model(admin, upstream, shared=True) as unlisted,
        _provider_model(admin, upstream, shared=False) as private,
        make_user().client() as chat,
    ):
        _configure(admin, SUBAGENTS_MODEL_IDS=[allowed, private])

        # Allowed model in SUBAGENTS_MODEL_IDS is offered, runs the sub-agent and reports back.
        prompt_ok = f"delegate allowed {uuid.uuid4().hex[:6]}"
        task_ok = f"inspect the pier {uuid.uuid4().hex[:6]}"
        upstream.queue(
            reply.tool_call(
                "delegate_task",
                {"task": task_ok, "model_id": allowed},
                match=reply.answering(prompt_ok),
            ),
            reply.text("Started.", match=reply.answering(prompt_ok)),
            reply.text("Pier is sound.", match=delegated(task_ok)),
            reply.text("Noted.", match=report_of(task_ok)),
        )
        turn_ok, _ = ask(chat, prompt_ok)
        [parent_ok] = [r for r in upstream.chat_requests() if reply.answering(prompt_ok)(r)][:1]
        assert _delegation_properties(parent_ok)["model_id"].get("enum") == [allowed], (
            f"global SUBAGENTS_MODEL_IDS did not offer only the readable allowed model: "
            f"{_delegation_properties(parent_ok)}"
        )
        assert _reported_result(upstream, task_ok) == "Pier is sound."
        [sub_ok] = _sub_agent_requests(upstream, task_ok)
        assert sub_ok["model"] == allowed, f"sub-agent ran on {sub_ok['model']}, not {allowed}"
        [stored] = _stored_subagent_chats(instance, turn_ok.chat_id)
        assert stored["models"] == [allowed], stored

        # Unlisted model and private (unreadable) model are both refused before any call.
        for refused in (unlisted, private):
            prompt_bad = f"delegate refused {uuid.uuid4().hex[:6]}"
            task_bad = f"inspect hidden berth {uuid.uuid4().hex[:6]}"
            upstream.queue(
                reply.tool_call(
                    "delegate_task",
                    {"task": task_bad, "model_id": refused},
                    match=reply.answering(prompt_bad),
                ),
                reply.text("Refused.", match=reply.answering(prompt_bad)),
            )
            ask(chat, prompt_bad)

            *_, wrap_up = [r for r in upstream.chat_requests() if reply.answering(prompt_bad)(r)]
            refusal = _tool_result(wrap_up)
            assert f"model {refused} is not available" in refusal, (
                f"delegation to {refused} was not refused: {refusal}"
            )
            assert f"Available models: {allowed}." in refusal, refusal
            assert _sub_agent_requests(upstream, task_bad) == [], (
                f"a sub-agent ran on refused model {refused}"
            )

        # Omitting model_id falls back to the current chat model.
        prompt_default = f"delegate default {uuid.uuid4().hex[:6]}"
        task_default = f"check the anchor {uuid.uuid4().hex[:6]}"
        upstream.queue(
            reply.tool_call(
                "delegate_task", {"task": task_default}, match=reply.answering(prompt_default)
            ),
            reply.text("Started.", match=reply.answering(prompt_default)),
            reply.text("Anchor holds.", match=delegated(task_default)),
            reply.text("Noted.", match=report_of(task_default)),
        )
        ask(chat, prompt_default)
        assert _reported_result(upstream, task_default) == "Anchor holds."
        [sub_default] = _sub_agent_requests(upstream, task_default)
        assert sub_default["model"] == MOCK_MODEL_ID, (
            f"omitting model_id ran on {sub_default['model']} instead of {MOCK_MODEL_ID}"
        )

    called_models = {r["model"] for r in upstream.chat_requests()}
    assert not called_models & {unlisted, private}, (
        f"refused models received upstream requests: {called_models}"
    )


def test_a_models_own_sub_agent_models_override_the_global_list(
    sub_agents_on, admin, make_user, upstream
):
    with (
        _provider_model(admin, upstream, shared=True) as global_model,
        _provider_model(admin, upstream, shared=True) as override_model,
        _preset_model(admin, meta={"subagents": {"model_ids": [override_model]}}) as lead_model,
        make_user().client() as chat,
    ):
        _configure(admin, SUBAGENTS_MODEL_IDS=[global_model])

        # The model's own list replaces the global list: override_model succeeds...
        prompt_override = f"delegate override {uuid.uuid4().hex[:6]}"
        task_override = f"sound the bell {uuid.uuid4().hex[:6]}"
        upstream.queue(
            reply.tool_call(
                "delegate_task",
                {"task": task_override, "model_id": override_model},
                match=reply.answering(prompt_override),
            ),
            reply.text("Started.", match=reply.answering(prompt_override)),
            reply.text("Bell rung.", match=delegated(task_override)),
            reply.text("Noted.", match=report_of(task_override)),
        )
        ask(chat, prompt_override, model=lead_model)
        [parent_override] = [
            r for r in upstream.chat_requests() if reply.answering(prompt_override)(r)
        ][:1]
        assert _delegation_properties(parent_override)["model_id"].get("enum") == [
            override_model
        ], (
            f"model-level subagents.model_ids did not replace global SUBAGENTS_MODEL_IDS: "
            f"{_delegation_properties(parent_override)}"
        )
        assert _reported_result(upstream, task_override) == "Bell rung."
        [sub_override] = _sub_agent_requests(upstream, task_override)
        assert sub_override["model"] == override_model

        # ...while global_model is refused on that model because the model's own list wins.
        prompt_blocked = f"delegate global on override {uuid.uuid4().hex[:6]}"
        task_blocked = f"check the mast {uuid.uuid4().hex[:6]}"
        upstream.queue(
            reply.tool_call(
                "delegate_task",
                {"task": task_blocked, "model_id": global_model},
                match=reply.answering(prompt_blocked),
            ),
            reply.text("Refused.", match=reply.answering(prompt_blocked)),
        )
        ask(chat, prompt_blocked, model=lead_model)
        *_, wrap_up = [r for r in upstream.chat_requests() if reply.answering(prompt_blocked)(r)]
        refusal = _tool_result(wrap_up)
        assert f"model {global_model} is not available" in refusal, refusal
        assert f"Available models: {override_model}." in refusal, refusal
        assert _sub_agent_requests(upstream, task_blocked) == []

        # Clearing SUBAGENTS_MODEL_IDS hides model_id and keeps delegations on the current model.
        _configure(admin, SUBAGENTS_MODEL_IDS=[])
        prompt_empty = f"delegate when empty {uuid.uuid4().hex[:6]}"
        task_empty = f"check the sails {uuid.uuid4().hex[:6]}"
        # since 5180e81407 a hidden model_id is refused, where it was dropped before
        upstream.queue(
            reply.tool_call(
                "delegate_task",
                {"task": task_empty, "model_id": global_model},
                match=reply.answering(prompt_empty),
            ),
            reply.tool_call(
                "delegate_task",
                {"task": task_empty},
                call_id="call_2",
                match=reply.answering(prompt_empty),
            ),
            reply.text("Started.", match=reply.answering(prompt_empty)),
            reply.text("Sails trim.", match=delegated(task_empty)),
            reply.text("Noted.", match=report_of(task_empty)),
        )
        ask(chat, prompt_empty)
        assert _reported_result(upstream, task_empty) == "Sails trim."
        first_empty, retry_empty, *_ = [
            r for r in upstream.chat_requests() if reply.answering(prompt_empty)(r)
        ]
        assert "model_id" not in _delegation_properties(first_empty), (
            f"model_id was still offered when SUBAGENTS_MODEL_IDS was empty: "
            f"{_delegation_properties(first_empty)}"
        )
        refusal = _tool_result(retry_empty)
        assert "does not take model_id" in refusal, (
            f"a model_id sent while SUBAGENTS_MODEL_IDS was empty was not refused: {refusal}"
        )
        [sub_empty] = _sub_agent_requests(upstream, task_empty)
        assert sub_empty["model"] == MOCK_MODEL_ID, (
            f"empty SUBAGENTS_MODEL_IDS let delegation run on {sub_empty['model']}"
        )

    assert global_model not in {r["model"] for r in upstream.chat_requests()}
