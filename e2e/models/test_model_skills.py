"""Journey: skills attached to a model in the editor, and what a chat on that model does with them.

A fresh admin attaches a skill in the model editor's Skills section and saves. A chat on that
model then carries the skill's instructions in the system prompt without any mention, and a chat
on the plain scripted model carries none. Detaching the skill in the editor and saving stops it
reaching the next chat, and a skill switched off after it was attached is not applied. A model
shared with everyone that carries a skill the chatting account may not read gives that account
none of its instructions, while a skill shared with the account does reach it. Where the model
uses native function calling with builtin tools and the admin has switched on lazy skill loading,
Open WebUI lists the attached skill by name and description only (in a tool round of its own
since 003c9e085), the provider is offered
the skill viewer, and when the model calls it the chat shows the call and the skill's instructions
reach the provider in the tool result. Unticking Skills under the editor's Builtin Tools and
saving withdraws the list and the viewer from the next chat, while the attached skill arrives in
full. Since 5cf7c0333 a chat sends its model's attached skills as selected, and selected skills
arrive in full unless `ENABLE_SKILL_LAZY_LOADING` (079fb19e7) is on. The Skills search list shows
each skill's description under its name (#33723, e6beee356), as the Tools list does.

`test_a_skill_attached_in_the_editor_reaches_a_chat_on_that_model` is red now and then on dev
896056690: since de73bb830 the reply in a new chat sometimes stays blank until a reload although the
server saved it whole (open-webui/open-webui#32091, fixed by 958ad3673).

Discriminates: passes on dev ebc6add67; in a backend copy whose chat middleware ignores the skills
a chat sends along for its model, the attach, detach, switched-off and unreadable-skill tests
fail; in one that no longer filters skills by what the chatting account may read, the
unreadable-skill test fails; in one that no longer skips switched-off skills, the switched-off
test fails; in one whose skill viewer answers an error or that leaves out the skill list, the
native test fails; in one that ignores the model's Skills toggle (55e1c44c9), or a
frontend build without the Skills entry in the editor's Builtin Tools, the toggle test fails.
Retargeted for 8d0ff76f2, whose editor picks skills from a search list and keeps the Skills switch
in its Builtin Tools section: passes on dev 76ad6f97c (3 of 3), and in a build of it whose editor
saves the model's settings as they were loaded the attach, detach, switched-off, unreadable-skill
and toggle tests fail.
The description test passes on dev e8c0ad85e and fails on a copy of the dev e8c0ad85e build whose
search lists show names only.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Callable

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from utils.chat_ui import chat_input, expect_reply, last_reply, send, tool_step
from utils.model_editor import offered_tool_names, pick, selector_row, set_checkbox

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

NO_BUILTIN_TOOLS = {"builtin_tools": False}
ADMIN_CONFIG = "/api/v1/auths/admin/config"
LAZY_LOADING = "ENABLE_SKILL_LAZY_LOADING"


def unique(text: str) -> str:
    return f"{text} {uuid.uuid4().hex[:6]}"


@pytest.fixture
def builder(make_user):
    """A fresh admin; the models and skills it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for model in client.get("/api/v1/models/list").json().get("items", []):
            if model["user_id"] == account.id:
                client.post("/api/v1/models/model/delete", json={"id": model["id"]})
        for skill in client.get("/api/v1/skills/list").json().get("items", []):
            if skill["user_id"] == account.id:
                client.delete(f"/api/v1/skills/id/{skill['id']}/delete")


@pytest.fixture
def make_skill(builder) -> Callable[..., dict]:
    """`make_skill(instructions, grants=[])` is a skill the builder made, with a unique name."""

    def create(instructions: str, grants: list[dict] | None = None) -> dict:
        skill = {"id": f"dock-{uuid.uuid4().hex[:8]}", "name": unique("Dock manners")}
        with builder.client() as client:
            created = client.post(
                "/api/v1/skills/create",
                json={
                    **skill,
                    "description": f"How to behave at the dock {skill['id']}",
                    "content": instructions,
                    "meta": {},
                    "access_grants": grants or [],
                },
            )
        assert created.status_code == 200, created.text
        return skill

    return create


@pytest.fixture
def make_model(builder) -> Callable[..., dict]:
    """`make_model(**meta)` is a preset on the scripted model that every account reads."""

    def create(params: dict | None = None, capabilities: dict | None = None) -> dict:
        model = {"id": f"skilled-{uuid.uuid4().hex[:8]}", "name": unique("Dockmaster")}
        with builder.client() as client:
            created = client.post(
                "/api/v1/models/create",
                json={
                    **model,
                    "base_model_id": MOCK_MODEL_ID,
                    "meta": {"capabilities": capabilities or {}},
                    "params": params or {},
                    "access_grants": [EVERYONE_READS],
                },
            )
        assert created.status_code == 200, created.text
        return model

    return create


@pytest.fixture
def lazy_skills(admin, preserve) -> None:
    """Selected skills are listed by name and loaded only through the skill viewer."""
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(ADMIN_CONFIG, json={**current.json(), LAZY_LOADING: True})
    assert saved.status_code == 200, saved.text
    assert saved.json().get(LAZY_LOADING) is True, f"{LAZY_LOADING} is gone: retarget this test"


def open_editor(page: Page, model: dict) -> Locator:
    target = f"/workspace/models/edit?id={model['id']}"
    if not page.url.endswith(target):
        page.goto(target)
    editor = page.get_by_role("main")
    expect(editor.get_by_placeholder("Model Name")).to_have_value(model["name"])
    return editor


def save(editor: Locator) -> None:
    editor.get_by_role("button", name="Save & Update").click()
    expect(editor.page).to_have_url(re.compile(r"/workspace/models/?$"))


def attach_in_editor(page: Page, model: dict, skill: dict) -> None:
    """Tick the skill in the model editor's Skills section and save."""
    editor = open_editor(page, model)
    pick(editor, "Skills", skill["name"])
    save(editor)


def detach_in_editor(page: Page, model: dict, skill: dict) -> None:
    editor = open_editor(page, model)
    pick(editor, "Skills", skill["name"], ticked=False)
    save(editor)


def open_chat_on(page: Page, model_id: str, name: str) -> None:
    target = f"/?model={model_id}"
    if not page.url.endswith(target):
        page.goto(target)
    expect(page.get_by_role("button", name=f"Selected model: {name}")).to_be_visible()
    expect(chat_input(page)).to_be_visible()


def system_text(request: dict) -> str:
    return "\n".join(
        str(entry["content"]) for entry in request["messages"] if entry["role"] == "system"
    )


def system_prompt_of(page: Page, upstream, question: str) -> str:
    """Send `question` in the open chat; the system prompt the provider got with it."""
    upstream.queue(reply.text("noted", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "noted")
    request = next(filter(reply.answering(question), upstream.chat_requests()))
    return system_text(request)


def reply_request(page: Page, upstream, question: str) -> dict:
    """Send `question` in the open chat; the request the provider got for it."""
    upstream.queue(reply.text("noted", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "noted")
    return next(filter(reply.answering(question), upstream.chat_requests()))


def test_a_skill_attached_in_the_editor_reaches_a_chat_on_that_model(
    page_for, builder, make_model, make_skill, upstream
):
    instructions = unique("Tie off the bow line first.")
    model, skill = make_model(capabilities=NO_BUILTIN_TOOLS), make_skill(instructions)
    page = page_for(builder, path=f"/workspace/models/edit?id={model['id']}")
    attach_in_editor(page, model, skill)

    open_chat_on(page, model["id"], model["name"])
    attached = system_prompt_of(page, upstream, "how do I moor?")
    open_chat_on(page, MOCK_MODEL_ID, MOCK_MODEL_ID)
    plain = system_prompt_of(page, upstream, "how do I moor here?")

    assert f'<skill id="{skill["id"]}"' in attached, attached
    assert f'name="{skill["name"]}">' in attached, attached
    assert instructions in attached, attached
    assert instructions not in plain, plain


def test_a_skill_detached_in_the_editor_stops_reaching_the_chat(
    page_for, builder, make_model, make_skill, upstream
):
    instructions = unique("Coil the stern line twice.")
    model, skill = make_model(capabilities=NO_BUILTIN_TOOLS), make_skill(instructions)
    page = page_for(builder, path=f"/workspace/models/edit?id={model['id']}")
    attach_in_editor(page, model, skill)
    open_chat_on(page, model["id"], model["name"])
    assert instructions in system_prompt_of(page, upstream, "how do I moor?")

    detach_in_editor(page, model, skill)

    open_chat_on(page, model["id"], model["name"])
    after = system_prompt_of(page, upstream, "and how do I leave?")
    assert instructions not in after, after


def test_a_switched_off_attached_skill_is_not_applied(
    page_for, builder, make_model, make_skill, upstream
):
    on_text, off_text = unique("Fenders go out first."), unique("Radio the harbour office.")
    model = make_model(capabilities=NO_BUILTIN_TOOLS)
    kept, switched_off = make_skill(on_text), make_skill(off_text)
    page = page_for(builder, path=f"/workspace/models/edit?id={model['id']}")
    attach_in_editor(page, model, kept)
    attach_in_editor(page, model, switched_off)
    with builder.client() as client:
        toggled = client.post(f"/api/v1/skills/id/{switched_off['id']}/toggle")
    assert toggled.status_code == 200 and toggled.json()["is_active"] is False, toggled.text

    open_chat_on(page, model["id"], model["name"])
    prompt = system_prompt_of(page, upstream, "how do I moor?")

    assert on_text in prompt, prompt
    assert off_text not in prompt, prompt


def test_a_skill_the_chatting_account_may_not_read_is_not_applied(
    page_for, builder, make_user, make_model, make_skill, upstream
):
    private_text, shared_text = unique("Private harbour code."), unique("Shared berth rules.")
    model = make_model(capabilities=NO_BUILTIN_TOOLS)
    private, shared = make_skill(private_text), make_skill(shared_text, [EVERYONE_READS])
    admin_page = page_for(builder, path=f"/workspace/models/edit?id={model['id']}")
    attach_in_editor(admin_page, model, private)
    attach_in_editor(admin_page, model, shared)

    page = page_for(make_user(), path=f"/?model={model['id']}")
    open_chat_on(page, model["id"], model["name"])
    prompt = system_prompt_of(page, upstream, "how do I moor?")

    assert shared_text in prompt, prompt
    assert private_text not in prompt, prompt


@pytest.mark.usefixtures("lazy_skills")
def test_native_function_calling_lists_the_skill_and_the_viewer_loads_it(
    page_for, builder, make_model, make_skill, upstream
):
    instructions = unique("Raise the green flag at dusk.")
    model = make_model(params={"function_calling": "native"})
    skill = make_skill(instructions)
    # since 3b6ee6254 lazy loading lists every readable skill without attaching it in the editor
    page = page_for(builder, path=f"/?model={model['id']}")
    open_chat_on(page, model["id"], model["name"])
    question = "what does the dock expect?"

    upstream.queue(
        reply.tool_call("view_skill", {"id": skill["id"]}, match=reply.answering(question)),
        reply.text("Flags at dusk.", match=reply.answering(question)),
    )
    send(page, question)
    expect_reply(page, "Flags at dusk.")

    answered = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    first, last = answered[0], answered[-1]
    manifest = "\n".join(reply.context_results(first, "list_available_skills"))
    offered = {tool["function"]["name"] for tool in first.get("tools") or []}
    tool_results = json.dumps(
        [entry for entry in reply.conversation(last) if entry["role"] == "tool"]
    )
    assert "<available_skills>" in manifest, manifest
    assert skill["name"] in manifest and f"How to behave at the dock {skill['id']}" in manifest
    assert instructions not in manifest, manifest
    assert "view_skill" in offered, sorted(offered)
    assert instructions in tool_results, tool_results
    expect(tool_step(last_reply(page), "Read skill", "view_skill")).to_be_visible()


@pytest.mark.usefixtures("lazy_skills")
def test_unticking_skills_in_the_editor_withdraws_the_list_and_the_viewer(
    page_for, builder, make_model, make_skill, upstream
):
    instructions = unique("Check the tide table.")
    model = make_model(params={"function_calling": "native"})
    skill = make_skill(instructions)
    page = page_for(builder, path=f"/?model={model['id']}")
    open_chat_on(page, model["id"], model["name"])
    ticked = reply_request(page, upstream, "when do we sail?")
    listed = "\n".join(reply.context_results(ticked, "list_available_skills"))
    assert "<available_skills>" in listed and skill["name"] in listed, listed
    assert "view_skill" in offered_tool_names(ticked)

    editor = open_editor(page, model)
    set_checkbox(editor, "Builtin Tools", "Skills", False)
    # since 3b6ee6254 the Skills selector shows only once lazy skill loading is off for the model
    pick(editor, "Skills", skill["name"])
    save(editor)

    open_chat_on(page, model["id"], model["name"])
    unticked = reply_request(page, upstream, "when do we sail now?")
    prompt = system_text(unticked)
    assert "<available_skills>" not in json.dumps(unticked["messages"]), unticked["messages"]
    assert "view_skill" not in offered_tool_names(unticked)
    assert "get_current_timestamp" in offered_tool_names(unticked)
    assert f'<skill id="{skill["id"]}"' in prompt and instructions in prompt, prompt


def test_the_skills_list_shows_each_skills_description(page_for, builder, make_model, make_skill):
    model, skill = make_model(), make_skill(unique("Coil the ropes."))
    editor = open_editor(page_for(builder, path=f"/workspace/models/edit?id={model['id']}"), model)

    selector_row(editor, "Skills").click()
    editor.page.get_by_placeholder("Search skills").fill(skill["name"])

    item = editor.page.get_by_role("menuitemcheckbox").filter(
        has=editor.page.get_by_text(skill["name"], exact=True)
    )
    expect(item).to_contain_text(f"How to behave at the dock {skill['id']}")
