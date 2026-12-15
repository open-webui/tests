"""Journey: what a model's settings in the workspace editor change in the chat on that model.

A fresh admin edits a preset on the scripted model in the workspace's model editor, saves it and
opens a chat on it. Unticking File Upload leaves the chat's upload marked as unsupported, and
unticking Web Search takes the Web Search toggle out of the chat. Web Search ticked as a default
feature starts a new chat with it on. Advanced params reach the provider with the chat, a tag
becomes a filter of the model selector and a prompt suggestion shows on the new chat and sends
itself. A tool ticked for the model is offered to the provider, a knowledge base attached to it is
searched when the model asks, a filter changes the message before it is sent and an action shows
under the reply and runs. A toggleable filter runs only while switched on in the chat, and one set
as a default filter starts switched on. A builtin tool category unticked for the model, or the
Builtin Tools capability as a whole, leaves those tools out of the chat. A model made in the
editor is private to its maker until the editor shares it with a group, whose members then see
it. With realtime voice calls on, a Realtime Voice set in the editor is the voice a call on the
model opens with, and cleared it falls back to the admin's; with calls on Standard the editor
offers no such field. A TTS voice set for the model reads its replies aloud, over the voice the
user picked for themselves. A revision typed on the right of the system prompt's Compare revision
editor and applied is the system prompt the model saves. Sending the system prompt is covered by
e2e/workspace/test_workspace_presets.py. The advanced params test was retargeted for
d4879a98b, whose Advanced Params heading is itself the button that shows them: it passes on
dev 0401b7522 (3 of 3) and fails in a build of it whose editor drops the params from the model.

Discriminates: passes on the dev 176d31d1d build; on a build of it whose editor saves without
the capabilities, default features, tags, prompt suggestions, tools, filters, actions and params,
and starts a new model shared with everyone, every test fails. With only the access grants left
out of the save, the group member never sees the model. In a backend copy that offers every
builtin tool whatever the model says, both builtin tool tests fail, in one that ignores the
knowledge attached to a model the knowledge test fails, in one that runs toggleable filters
whether switched on or not the toggle test fails, and in one that never runs them both toggleable
filter tests fail. The realtime voice tests pass on the dev ebc6add67 build, and the first fails
on a build of it whose editor saves without the Realtime Voice. In a frontend build whose Read
Aloud skips the model's own voice the TTS voice test fails.
Retargeted for 8d0ff76f2, whose editor folds its settings into sections that open on a click, turns
its checkboxes into switches and picks tools, skills, filters, actions and knowledge from a search
list: passes on dev 76ad6f97c (3 of 3), and in a build of it whose editor saves the model's settings
as they were loaded every test that saves an edit fails.
The compare test passes on dev c143625cc (3 of 3) and fails in a build of it whose Apply hands
back the left side, the original.
The Tools search list shows each tool's description under its name (#33723): passes on dev
f659c0d12 and fails in a build of it whose list shows names only.
Retargeted for e32d2f75b, whose editor picks the base model with the chat's model selector (Select
a base model): the sharing test passes on dev b40891e0a (3 of 3) and fails in a backend copy of it
that makes every new model readable by everyone.
Retargeted for 0ba0a4d7e (#34433), which renames the editor's Capabilities section to Features.
Retargeted for 67863f310, which moves the default features into Features under the caption "Start
enabled in new chats", with the names of their capabilities.
Retargeted for 187d2ed3e, whose Advanced Params add a Temperature from the Add parameter list.
Retargeted for 325e066a6, which folds calculate_timestamp into get_current_timestamp.
Retargeted for 792e3a2f0, which places the new chat's suggestions inside the Home widgets list, so
the prompt suggestion is scoped to the Suggested list.
"""

from __future__ import annotations

import json
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.audio_engine import VOICE, serve_audio_engine, using_audio_engine
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.plugins import installed_function
from harness.python_tools import EVERYONE_READS, python_tool
from harness.realtime_provider import VOICE as REALTIME_VOICE
from harness.realtime_provider import (
    next_event,
    realtime_call,
    serving_realtime_provider,
    using_realtime,
)
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results
from utils.chat_ui import (
    chat_input,
    conversation,
    expect_reply,
    open_input_menu,
    open_integrations_menu,
    send,
)
from utils.member_picker import pick_member
from utils.model_editor import pick, section, selector_row, set_checkbox, set_default_feature
from utils.model_params import set_number
from utils.model_selector import model_search
from utils.speech_audio import silent_wav
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

LOCKER_TOOL = """class Tools:
    async def lookup_locker(self, number: int) -> str:
        \"\"\"Look up who holds a locker.

        :param number: the locker number
        \"\"\"
        return f"Locker {number} belongs to Ada."
"""

FILTER_SOURCE = """class Filter:
    async def inlet(self, body: dict, __user__=None) -> dict:
        body["messages"][-1]["content"] += " (checked at the harbour gate)"
        return body
"""

ACTION_SOURCE = """class Action:
    async def action(self, body: dict, __user__=None, __event_emitter__=None):
        await __event_emitter__(
            {"type": "notification", "data": {"type": "success", "content": "Logged at the desk"}}
        )
"""


def unique(text: str) -> str:
    return f"{text} {uuid.uuid4().hex[:6]}"


@pytest.fixture
def builder(make_user):
    """A fresh admin; the models it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for model in client.get("/api/v1/models/list").json().get("items", []):
            if model["user_id"] == account.id:
                client.post("/api/v1/models/model/delete", json={"id": model["id"]})


@pytest.fixture
def preset(builder) -> dict:
    """A preset on the scripted model that the builder made over the API, every account reads."""
    model = {"id": f"editor-{uuid.uuid4().hex[:8]}", "name": unique("Harbour guide")}
    with builder.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                **model,
                "base_model_id": MOCK_MODEL_ID,
                "meta": {},
                "params": {},
                "access_grants": [EVERYONE_READS],
            },
        )
    assert created.status_code == 200, created.text
    return model


@pytest.fixture
def web_search_on(admin, preserve, listener) -> None:
    preserve(RETRIEVAL_CONFIG)
    with admin.client() as client:
        save_web_settings(client, **serve_search_results(listener, []))


def editor_path(model: dict) -> str:
    return f"/workspace/models/edit?id={model['id']}"


def chat_path(model: dict) -> str:
    return f"/?model={model['id']}"


def open_editor(page: Page, model: dict) -> Locator:
    target = editor_path(model)
    if not page.url.endswith(target):
        page.goto(target)
    editor = page.get_by_role("main")
    expect(editor.get_by_placeholder("Model Name")).to_have_value(model["name"])
    return editor


def save(editor: Locator) -> None:
    editor.get_by_role("button", name="Save & Update").click()
    expect(editor.page).to_have_url(re.compile(r"/workspace/models/?$"))


def open_chat_on(page: Page, model: dict) -> None:
    target = chat_path(model)
    if not page.url.endswith(target):
        page.goto(target)
    expect(page.get_by_role("button", name=f"Selected model: {model['name']}")).to_be_visible()
    expect(chat_input(page)).to_be_visible()


def web_search_toggle(page: Page) -> Locator:
    return page.get_by_role("menu").get_by_role("menuitemcheckbox", name="Web Search")


def model_option(page: Page, name: str) -> Locator:
    return page.get_by_role("listbox", name="Available models").get_by_role(
        "option", name=f"Select {name} model"
    )


def sent_request(page: Page, upstream, question: str) -> dict:
    """Send `question` in the open chat; the request the provider got for it."""
    upstream.queue(reply.text("noted", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "noted")
    return next(filter(reply.answering(question), upstream.chat_requests()))


def test_unticking_file_upload_leaves_the_upload_unsupported(page_for, builder, preset):
    page = page_for(builder, path=chat_path(preset))
    open_chat_on(page, preset)
    with page.expect_file_chooser():
        open_input_menu(page).get_by_role("menuitem", name="Upload Files").click()

    editor = open_editor(page, preset)
    set_checkbox(editor, "Features", "File Upload", False)
    save(editor)

    open_chat_on(page, preset)
    menu = open_input_menu(page)
    unsupported = tooltip_button(menu, "Model(s) do not support file upload", "menuitem")
    expect(unsupported).to_have_text("Upload Files")


def test_unticking_web_search_takes_the_toggle_out_of_the_chat(
    page_for, builder, preset, web_search_on
):
    page = page_for(builder, path=chat_path(preset))
    open_chat_on(page, preset)
    open_integrations_menu(page)
    expect(web_search_toggle(page)).to_be_visible()

    editor = open_editor(page, preset)
    set_checkbox(editor, "Features", "Web Search", False)
    save(editor)

    open_chat_on(page, preset)
    open_integrations_menu(page)
    expect(web_search_toggle(page)).to_have_count(0)


def test_web_search_as_a_default_feature_is_on_in_a_new_chat(
    page_for, builder, preset, upstream, web_search_on
):
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    set_default_feature(editor, "Web Search", True)
    save(editor)

    open_chat_on(page, preset)
    open_integrations_menu(page)
    expect(web_search_toggle(page)).to_have_attribute("aria-checked", "true")
    page.keyboard.press("Escape")

    def is_chat_request(request) -> bool:
        return request.method == "POST" and request.url.endswith("/api/chat/completions")

    upstream.queue(reply.text("searched", match=reply.answering("any news?")))
    with page.expect_request(is_chat_request) as sent:
        send(page, "any news?")
    assert (sent.value.post_data_json.get("features") or {}).get("web_search") is True


TIME_TOOLS = {"get_current_timestamp"}


def offered_tool_names(page: Page, upstream, question: str) -> set[str]:
    return {tool["function"]["name"] for tool in sent_request(page, upstream, question)["tools"]}


def test_an_unticked_builtin_tool_is_left_out_of_the_chat(page_for, builder, preset, upstream):
    page = page_for(builder, path=chat_path(preset))
    open_chat_on(page, preset)
    before = offered_tool_names(page, upstream, "what time is it?")
    assert TIME_TOOLS | {"ask_user"} <= before, before

    editor = open_editor(page, preset)
    set_checkbox(editor, "Builtin Tools", "Time & Calculation", False)
    save(editor)

    open_chat_on(page, preset)
    after = offered_tool_names(page, upstream, "what time is it now?")
    assert not TIME_TOOLS & after, after
    assert "ask_user" in after


def test_unticking_the_builtin_tools_capability_offers_none_of_them(
    page_for, builder, preset, upstream
):
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    set_checkbox(editor, "Features", "Builtin Tools", False)
    save(editor)

    open_chat_on(page, preset)
    request = sent_request(page, upstream, "what time is it?")
    offered = {tool["function"]["name"] for tool in request.get("tools") or []}
    assert not (TIME_TOOLS | {"ask_user"}) & offered, offered


def test_advanced_params_reach_the_provider(page_for, builder, preset, upstream):
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    editor.get_by_role("button", name="Advanced Params").click()
    set_number(editor, "Temperature", "0.3")
    set_number(editor, "Seed", "4242")
    save(editor)

    open_chat_on(page, preset)
    request = sent_request(page, upstream, "how warm is the water?")

    assert request["temperature"] == 0.3
    assert request["seed"] == 4242


def test_a_tag_filters_the_model_selector(page_for, builder, preset):
    tag = f"harbour{uuid.uuid4().hex[:6]}"
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    editor.get_by_placeholder("Add a tag...").fill(tag)
    editor.get_by_placeholder("Add a tag...").press("Enter")
    expect(editor.get_by_text(tag, exact=True)).to_be_visible()
    save(editor)

    open_chat_on(page, preset)
    page.get_by_role("button", name=f"Selected model: {preset['name']}").click()
    expect(model_option(page, MOCK_MODEL_ID)).to_be_visible()
    page.get_by_role("button", name="All", exact=True).click()
    page.get_by_role("button", name=tag, exact=True).click()

    expect(model_option(page, preset["name"])).to_be_visible()
    expect(model_option(page, MOCK_MODEL_ID)).to_have_count(0)


def test_a_prompt_suggestion_shows_on_the_new_chat_and_sends(page_for, builder, preset, upstream):
    title, content = unique("Tide times"), unique("When is high tide in the harbour today?")
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    prompts = section(editor, "Prompts")
    prompts.get_by_role("button", name="Customize").click()
    prompts.get_by_role("textbox", name="Prompt", exact=True).fill(content)
    prompts.get_by_text("Display text").click()
    prompts.get_by_role("textbox", name="Title", exact=True).fill(title)
    save(editor)

    open_chat_on(page, preset)
    upstream.queue(reply.text("At noon.", match=reply.answering(content)))
    page.get_by_role("list", name="Suggested").get_by_role("listitem").filter(
        has_text=title
    ).click()

    expect_reply(page, "At noon.")
    sent = next(filter(reply.answering(content), upstream.chat_requests()))
    assert reply.conversation(sent)[-1] == {"role": "user", "content": content}


def test_a_tool_ticked_in_the_editor_is_offered_with_the_chat(
    page_for, admin, builder, preset, upstream
):
    tool_name = unique("Locker desk")
    with python_tool(admin, LOCKER_TOOL, name=tool_name):
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        pick(editor, "Tools", tool_name)
        save(editor)

        open_chat_on(page, preset)
        request = sent_request(page, upstream, "who holds locker 7?")

    offered = {tool["function"]["name"] for tool in request.get("tools") or []}
    assert "lookup_locker" in offered, f"the model's tool was not offered: {sorted(offered)}"


def test_a_knowledge_base_attached_in_the_editor_is_searched_for_the_chat(
    page_for, builder, preset, upstream
):
    base_name = unique("Lighthouse log")
    question = "who keeps the lighthouse?"
    with (
        builder.client() as client,
        knowledge_base(client, name=base_name) as knowledge_id,
    ):
        add_text_file(client, knowledge_id, "keepers.txt", "The lighthouse keeper is Morag.")
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        knowledge_button = editor.get_by_role("button", name=re.compile("^Knowledge")).and_(
            editor.locator("button[aria-expanded]")
        )
        knowledge_button.click()
        page.get_by_placeholder("Search knowledge").fill(base_name)
        page.get_by_role("menuitem", name=base_name).click()
        page.get_by_role("menuitem", name="Done").click()
        expect(knowledge_button).to_contain_text(base_name)
        save(editor)

        open_chat_on(page, preset)
        upstream.queue(
            reply.tool_call(
                "query_knowledge_files",
                {"query": "lighthouse keeper"},
                match=reply.answering(question),
            ),
            reply.text("Morag keeps it.", match=reply.answering(question)),
        )
        send(page, question)
        expect_reply(page, "Morag keeps it.")

    answered = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    offered = {tool["function"]["name"] for tool in answered[0].get("tools") or []}
    assert "list_knowledge" in offered, f"the model's knowledge was not offered: {sorted(offered)}"
    tool_results = [entry for entry in answered[-1]["messages"] if entry["role"] == "tool"]
    assert "Morag" in json.dumps(tool_results), tool_results


def test_a_filter_ticked_in_the_editor_runs_on_the_chat(page_for, admin, builder, preset, upstream):
    with installed_function(admin, FILTER_SOURCE) as filter_id:
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        pick(editor, "Filters", filter_id)
        save(editor)

        open_chat_on(page, preset)
        request = sent_request(page, upstream, "may I moor here?")

    assert reply.conversation(request)[-1]["content"] == (
        "may I moor here? (checked at the harbour gate)"
    )


TOGGLE_FILTER_SOURCE = """class Filter:
    def __init__(self):
        self.toggle = True

    async def inlet(self, body: dict, __user__=None) -> dict:
        body["messages"][-1]["content"] += " (logged by the harbour master)"
        return body
"""


def filter_switch(page: Page, filter_id: str) -> Locator:
    """The filter's switch in the chat's Integrations menu."""
    open_integrations_menu(page)
    return page.get_by_role("menu").get_by_role("menuitemcheckbox", name=re.compile(filter_id))


def test_a_toggleable_filter_runs_only_while_switched_on_in_the_chat(
    page_for, admin, builder, preset, upstream
):
    with installed_function(admin, TOGGLE_FILTER_SOURCE) as filter_id:
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        pick(editor, "Filters", filter_id)
        save(editor)

        open_chat_on(page, preset)
        expect(filter_switch(page, filter_id)).to_have_attribute("aria-checked", "false")
        page.keyboard.press("Escape")
        expect(page.get_by_role("menu")).to_have_count(0)
        assert reply.conversation(sent_request(page, upstream, "may I moor?"))[-1]["content"] == (
            "may I moor?"
        )

        switch = filter_switch(page, filter_id)
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        page.keyboard.press("Escape")
        expect(page.get_by_role("menu")).to_have_count(0)
        request = sent_request(page, upstream, "may I moor now?")

    assert reply.conversation(request)[-1]["content"] == (
        "may I moor now? (logged by the harbour master)"
    )


def test_a_default_filter_starts_switched_on_in_a_new_chat(
    page_for, admin, builder, preset, upstream
):
    with installed_function(admin, TOGGLE_FILTER_SOURCE) as filter_id:
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        pick(editor, "Filters", filter_id)
        selector_row(editor, "Filters").click()
        page.get_by_role("switch", name="Start enabled in new chats").click()
        page.get_by_role("menuitem", name="Done").click()
        save(editor)

        open_chat_on(page, preset)
        expect(filter_switch(page, filter_id)).to_have_attribute("aria-checked", "true")
        page.keyboard.press("Escape")
        expect(page.get_by_role("menu")).to_have_count(0)
        request = sent_request(page, upstream, "may I anchor here?")

    assert reply.conversation(request)[-1]["content"] == (
        "may I anchor here? (logged by the harbour master)"
    )


def test_an_action_ticked_in_the_editor_shows_under_the_reply_and_runs(
    page_for, admin, builder, preset, upstream
):
    with installed_function(admin, ACTION_SOURCE) as action_id:
        page = page_for(builder, path=editor_path(preset))
        editor = open_editor(page, preset)
        pick(editor, "Actions", action_id)
        save(editor)

        open_chat_on(page, preset)
        sent_request(page, upstream, "log my arrival")
        page.get_by_role("button", name=action_id, exact=True).click()

        expect(page.get_by_text("Logged at the desk")).to_be_visible()


@pytest.fixture
def crew(admin, make_user):
    """A member of a fresh group and a user outside it; the group is deleted afterwards."""
    member, stranger = make_user(), make_user()
    name = unique("Harbour crew")
    with admin.client() as client:
        created = client.post("/api/v1/groups/create", json={"name": name, "description": ""})
        assert created.status_code == 200, created.text
        group_id = created.json()["id"]
        added = client.post(
            f"/api/v1/groups/id/{group_id}/users/add", json={"user_ids": [member.id]}
        )
        assert added.status_code == 200, added.text
    yield name, member, stranger
    with admin.client() as client:
        client.delete(f"/api/v1/groups/id/{group_id}/delete")


def sees_model(account, model_id: str) -> bool:
    with account.client() as client:
        listed = client.get("/api/models")
    listed.raise_for_status()
    return model_id in {model["id"] for model in listed.json()["data"]}


def test_a_new_model_is_private_until_shared_with_a_group(page_for, builder, crew):
    group_name, member, stranger = crew
    model = {"id": f"editor-{uuid.uuid4().hex[:8]}", "name": unique("Crew guide")}
    page = page_for(builder, path="/workspace/models/create")
    editor = page.get_by_role("main")
    editor.get_by_placeholder("Model Name").fill(model["name"])
    editor.get_by_placeholder("Model ID").fill(model["id"])
    editor.get_by_role("button", name="Select a base model", exact=True).click()
    model_search(page).fill(MOCK_MODEL_ID)
    model_option(page, MOCK_MODEL_ID).click()
    editor.get_by_role("button", name="Save & Create").click()
    expect(page).to_have_url(re.compile(r"/workspace/models/?$"))
    assert not sees_model(member, model["id"]), "a new model was visible to another user"

    editor = open_editor(page, model)
    editor.get_by_role("button", name="Access", exact=True).click()
    access = page.get_by_role("dialog").filter(has_text="Access Control")
    access.get_by_role("button", name="Add Access").click()
    picker = page.get_by_role("dialog").filter(has_text="Add Access").last
    picker.get_by_placeholder("Search").fill(group_name)
    pick_member(picker, re.compile(re.escape(group_name)))
    picker.get_by_role("button", name="Add", exact=True).click()
    expect(access.get_by_text(group_name)).to_be_visible()
    # a saved model's access is stored as soon as it changes, not by Save & Update
    expect(page.locator("[data-sonner-toast]").get_by_text("Saved", exact=True)).to_be_visible()
    page.keyboard.press("Escape")

    member_page = page_for(member)
    member_page.get_by_role("button", name=re.compile("^Selected model")).click()
    model_search(member_page).fill(model["name"])
    expect(model_option(member_page, model["name"])).to_be_visible()
    assert not sees_model(stranger, model["id"]), "sharing with a group showed it to everyone"


@pytest.fixture
def realtime_calls(admin):
    with serving_realtime_provider() as provider:
        with admin.client() as client, using_realtime(client, provider):
            yield provider


def stored_meta(actor, model: dict) -> dict:
    with actor.client() as client:
        fetched = client.get("/api/v1/models/model", params={"id": model["id"]})
        fetched.raise_for_status()
        return fetched.json()["meta"]


def call_voice(actor, model: dict) -> str:
    """The voice a realtime call on the model is opened with."""
    with realtime_call(actor.base_url, actor.token, model["id"]) as call:
        return next_event(call, "bridge.ready")["voice"]


def test_a_realtime_voice_set_in_the_editor_is_the_voice_of_calls_on_the_model(
    page_for, builder, preset, realtime_calls, make_user
):
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    voice_box = section(editor, "Voice").get_by_role("combobox", name="Realtime Voice")
    expect(voice_box).to_have_attribute("placeholder", "Admin default")

    voice_box.fill("cedar")
    save(editor)

    assert stored_meta(builder, preset)["voice"] == {"voice": "cedar"}
    assert call_voice(make_user(), preset) == "cedar"
    realtime_calls.wait_for(lambda: realtime_calls.calls, "a call")
    assert realtime_calls.calls[-1].session["audio"]["output"]["voice"] == "cedar"

    editor = open_editor(page, preset)
    voice_box = section(editor, "Voice").get_by_role("combobox", name="Realtime Voice")
    expect(voice_box).to_have_value("cedar")
    voice_box.fill("")
    save(editor)

    assert stored_meta(builder, preset).get("voice") is None
    assert call_voice(make_user(), preset) == REALTIME_VOICE


def test_the_editor_offers_no_realtime_voice_while_calls_are_standard(page_for, builder, preset):
    voice = section(open_editor(page_for(builder, path=editor_path(preset)), preset), "Voice")

    expect(voice.get_by_text("TTS Voice", exact=True)).to_be_visible()
    expect(voice.get_by_role("combobox", name="Realtime Voice")).to_have_count(0)


def test_a_tts_voice_set_in_the_editor_reads_the_replies_over_the_users_own(
    page_for, admin, make_user, builder, preset, listener, upstream
):
    engine = serve_audio_engine(listener)
    engine.speech = silent_wav(0.5)
    engine.voices |= {"lighthouse": "The Lighthouse", "storyteller": "The Storyteller"}
    reader = make_user()
    with reader.client() as client:
        own_voice = {"voice": "storyteller", "defaultVoice": VOICE}
        saved = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"audio": {"tts": own_voice}}}
        )
    assert saved.status_code == 200, saved.text

    with admin.client() as client, using_audio_engine(client, engine):
        editor = open_editor(page_for(builder, path=editor_path(preset)), preset)
        section(editor, "Voice").get_by_placeholder("e.g. alloy, echo, shimmer").fill("lighthouse")
        save(editor)

        page = page_for(reader, path=chat_path(preset))
        open_chat_on(page, preset)
        question = unique("which light is that?")
        answer = unique("That is the harbour light.")
        upstream.queue(reply.text(answer, match=reply.answering(question)))
        send(page, question)
        expect_reply(page, answer)
        with page.expect_response(lambda response: "/api/v1/audio/speech" in response.url):
            conversation(page).get_by_role("button", name="Read Aloud").last.click()

    spoken = engine.speech_requests()
    voices = [request["voice"] for request in spoken if answer in request["input"]]
    assert voices == ["lighthouse"], f"the model's reply was read in {voices}"


def test_a_revision_applied_from_compare_is_the_saved_system_prompt(page_for, builder, preset):
    original = "Answer as the harbour master."
    revised = unique("Answer as the harbour master, in one short sentence.")
    page = page_for(builder, path=editor_path(preset))
    editor = open_editor(page, preset)
    prompt_box = editor.get_by_role("textbox", name="System Prompt", exact=True)
    prompt_box.fill(original)

    editor.get_by_role("button", name="Compare revision").click()
    compare = page.get_by_role("dialog", name="Compare revision")
    expect(compare.get_by_role("textbox", name="Original")).to_have_text(original)
    compare.get_by_role("textbox", name="Proposed revision").click()
    page.keyboard.type(revised)
    compare.get_by_role("button", name="Apply to draft").click()

    expect(compare).to_have_count(0)
    expect(prompt_box).to_have_value(revised)
    save(editor)
    with builder.client() as client:
        fetched = client.get("/api/v1/models/model", params={"id": preset["id"]})
        fetched.raise_for_status()
        stored = fetched.json()
    assert stored["params"]["system"] == revised


def test_the_tools_list_shows_each_tools_description(page_for, admin, builder, preset):
    name = unique("Locker desk")
    description = unique("Looks up who holds a locker")
    tool_id = f"lockers_{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": name,
                "content": LOCKER_TOOL,
                "meta": {"description": description},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert created.status_code == 200, created.text
    try:
        editor = open_editor(page_for(builder, path=editor_path(preset)), preset)
        selector_row(editor, "Tools").click()
        editor.page.get_by_placeholder("Search tools").fill(name)
        item = editor.page.get_by_role("menuitemcheckbox", name=re.compile(re.escape(name)))
        expect(item).to_contain_text(description)
    finally:
        with admin.client() as client:
            client.delete(f"/api/v1/tools/id/{tool_id}/delete")
