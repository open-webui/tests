"""Journey: each capability switch in the model editor, and what it changes in a chat on the model.

A fresh admin unticks or ticks one capability of a preset on the scripted model in the workspace's
model editor, saves it and opens a chat on it, after a first look at the same chat with the switch
as it was. Without Vision a picture attached in the chat input is refused with a notice and never
attached, while an SVG, which the models docs page says is read as a document, still goes up.
Without Preload files (File Context) the text of a file attached in the chat stays out of the
message and the model is offered the chat file tools to read it instead; left unset it shows off in
native function calling, and saving another change in the editor keeps it unset (bd6fc15be). Without
Citations the reply shows no sources, neither the inline source chips nor the sources row under it.
With Usage ticked the provider is asked to report token counts (e2e/chat/test_reply_usage.py shows
them). Without Image Generation the chat's Image switch is gone although the admin has image
generation on. Without Memory a stored memory no longer reaches the model, as context or through the
memory tools. The Title, Tags and Follow Up Generation switches show in the editor only while the
matching task is on instance-wide, and unticking one is stored on the model. Without Terminal a new
chat drops the terminal picked before and the model is not handed it; the Terminal menu itself
stays, as since 6ef26be29 picking a terminal also lists its agents as models. An unticked capability
is no longer offered as a default feature, which since 98f23b17a (#32963) lists only a capability
whose global feature is on, so the test turns web search and image generation on first. File Upload,
Web Search, Builtin Tools and the Time category are covered in e2e/models/test_model_editor.py,
Status Updates in e2e/chat/test_status_updates.py; the Code Interpreter is legacy and left out.

`test_unticking_file_context_keeps_the_file_text_out_and_offers_the_file_tools` is red now and then
on dev 896056690: since de73bb830 the reply in a new chat sometimes stays blank until a reload
although the server saved it whole (open-webui/open-webui#32091, fixed by 958ad3673).

Discriminates: passes on the dev ebc6add67 build. In a frontend build whose chat input ignores the
Vision and Image Generation capabilities those two tests fail, in one whose replies
ignore the Citations capability the citations test fails and in one whose editor lists every
default feature the default feature test fails. In a backend copy that injects file text whatever
File Context says the file context test fails, in one that never asks for usage the usage test
fails and in one that ignores the Memory capability the memory test fails. Retargeted for
6ef26be29, which keeps the Terminal menu for every model: passes on dev 144dec942 (5 of 5), and in
its build with the new chat's reset of the picked terminal removed the terminal test fails.
Retargeted for 8d0ff76f2, whose capabilities are switches in sections that open on a click: passes
on dev 76ad6f97c (3 of 3), and in a build of it whose editor saves the model's settings as they were
loaded every test that saves an edit fails. The Preload files default test passes on dev
f659c0d12 (3 of 3), and in a backend copy that stores `file_context` off on every model update it
fails.
Retargeted for 0ba0a4d7e (#34433), which renames the editor's Capabilities section to Features.
Retargeted for 67863f310, which moves the default features into Features under the caption "Start
enabled in new chats", with the names of their capabilities, and for the terminals to machines
rename (c5c42fe3b, df6be8c3a), which calls the Terminal capability and the chat's menu Machine.
Retargeted for 222785d71, which folds `add_memory` into `update_memory`, and c4ccae698, which
replaces `view_knowledge_file` with `view_file` so `view_file` is also offered by the knowledge
category when Preload files is on.

The task switch tests pass on dev cb4b685bc (3 of 3); on its parent the editor has no such
switches and the first fails.

`test_unticking_terminal_drops_the_picked_terminal_from_a_new_chat` is red on dev 53d741157: with a
machine picked, opening the model's link opens the model picker instead of selecting the model
(open-webui/open-webui#34800).
"""

from __future__ import annotations

import base64
import json
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.channel_chat import serve_openai_images
from harness.image_engines import IMAGES_CONFIG, PNG_BASE64, save_image_settings
from harness.listener import json_answer
from harness.python_tools import EVERYONE_READS
from harness.terminal_server import TERMINAL_SERVERS_CONFIG, configure_terminals, serving_terminal
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings
from utils.cached_chat import attach
from utils.chat_ui import conversation, expect_reply, last_reply, open_integrations_menu, send
from utils.model_editor import (
    chat_on,
    chat_path,
    default_feature,
    editor_path,
    model_editor,
    offered_tool_names,
    open_chat_on,
    open_editor,
    save,
    section,
    sent_request,
    set_checkbox,
    switches,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

PICTURE = base64.b64decode(PNG_BASE64)
HARBOUR_CHART = '<svg xmlns="http://www.w3.org/2000/svg"><text>Pier 7</text></svg>'
FERRY_NOTES = ("ferry.txt", "The ferry leaves pier 7 at 06:40 daily.")
CHAT_FILE_TOOLS = {"list_chat_files", "query_chat_files", "grep_chat_files"}
MEMORY_TOOLS = {"search_memories", "update_memory", "list_memories"}
TERMINAL_NAME = "Harbour shell"
RUN_COMMAND_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {"operationId": "run_command", "responses": {"200": {"description": "ok"}}}
        }
    },
}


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
    model = {"id": f"capable-{uuid.uuid4().hex[:8]}", "name": unique("Ferry desk")}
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


def switch_capability(page: Page, model: dict, label: str, checked: bool) -> None:
    editor = (
        model_editor(page, model)
        if page.url.endswith(editor_path(model))
        else open_editor(page, model)
    )
    set_checkbox(editor, "Features", label, checked)
    save(editor)


def image_preview(page: Page) -> Locator:
    """The picture attached in the chat input, waiting to be sent."""
    return page.get_by_role("button", name="Show image preview")


def test_unticking_vision_refuses_a_picture_attached_in_the_chat(page_for, builder, preset):
    page = page_for(builder, path=chat_path(preset))
    chat_on(page, preset)
    attach(page, "harbour.png", PICTURE, "image/png")
    expect(image_preview(page)).to_be_visible()

    switch_capability(page, preset, "Vision", False)

    # a page of its own: a new chat in this tab brings back the first picture as an unsent draft
    fresh = page_for(builder, path=chat_path(preset))
    chat_on(fresh, preset)
    attach(fresh, "harbour.png", PICTURE, "image/png")
    expect(fresh.get_by_text("Selected model(s) do not support image inputs")).to_be_visible()
    expect(image_preview(fresh)).to_have_count(0)

    # an SVG is read as a document, so it still goes up as a file
    attach(fresh, "chart.svg", HARBOUR_CHART, "image/svg+xml")
    expect(fresh.locator("form").get_by_text("chart.svg")).to_be_visible()


def ask_about_attached_notes(page: Page, upstream, question: str) -> dict:
    attach(page, *FERRY_NOTES)
    expect(page.locator("form").get_by_text(FERRY_NOTES[0])).to_be_visible()
    return sent_request(page, upstream, question)


def test_unticking_file_context_keeps_the_file_text_out_and_offers_the_file_tools(
    page_for, builder, preset, upstream
):
    page = page_for(builder, path=editor_path(preset))
    # since bd6fc15be File Context (Preload files since 131783e54) starts off in native mode
    switch_capability(page, preset, "Preload files", True)
    open_chat_on(page, preset)
    with_context = ask_about_attached_notes(page, upstream, "when does the ferry leave?")
    assert "06:40" in str(with_context["messages"])
    assert not CHAT_FILE_TOOLS & offered_tool_names(with_context)

    switch_capability(page, preset, "Preload files", False)

    open_chat_on(page, preset)
    without_context = ask_about_attached_notes(page, upstream, "when does the ferry go?")
    assert "06:40" not in str(without_context["messages"])
    offered = offered_tool_names(without_context)
    assert CHAT_FILE_TOOLS <= offered, f"the chat file tools were not offered: {sorted(offered)}"


def test_preload_files_shows_off_in_native_mode_and_saving_keeps_it_unset(page_for, builder):
    model = {"id": f"mode-{uuid.uuid4().hex[:8]}", "name": unique("Ferry desk")}
    with builder.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                **model,
                "base_model_id": MOCK_MODEL_ID,
                "meta": {},
                "params": {"function_calling": "native"},
                "access_grants": [EVERYONE_READS],
            },
        )
    assert created.status_code == 200, created.text
    page = page_for(builder, path=editor_path(model))

    editor = model_editor(page, model)
    capabilities = section(editor, "Features")
    preload = capabilities.get_by_role("switch", name="Preload files", exact=True)
    expect(preload).to_have_attribute("aria-checked", "false")
    # Save stays greyed out until something changed, so the admin renames the model
    editor.get_by_placeholder("Model Name").fill(unique("Ferry counter"))
    save(editor)

    with builder.client() as client:
        stored = client.get("/api/v1/models/model", params={"id": model["id"]}).json()
    # an untouched switch must keep following the mode, not freeze what it showed
    assert "file_context" not in (stored["meta"].get("capabilities") or {}), stored["meta"]


def cited_answer(page: Page, upstream, question: str) -> Locator:
    """Ask about an attached file; the model cites it as `[1]`. Returns the reply."""
    attach(page, *FERRY_NOTES)
    expect(page.locator("form").get_by_text(FERRY_NOTES[0])).to_be_visible()
    upstream.queue(reply.text("It leaves at 06:40 [1].", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "It leaves at 06:40")
    return last_reply(page)


def test_unticking_citations_shows_no_sources_with_the_reply(page_for, builder, preset, upstream):
    page = page_for(builder, path=editor_path(preset))
    # the attached file's text is the source cited; Preload files starts off since bd6fc15be
    switch_capability(page, preset, "Preload files", True)
    open_chat_on(page, preset)
    cited = cited_answer(page, upstream, "when does the ferry leave?")
    expect(cited.get_by_role("button", name=f"View source: {FERRY_NOTES[0]}")).to_be_visible()
    expect(cited.get_by_role("button", name="Toggle 1 source")).to_be_visible()

    switch_capability(page, preset, "Citations", False)

    open_chat_on(page, preset)
    uncited = cited_answer(page, upstream, "when does the ferry go?")
    expect(uncited).to_contain_text("It leaves at 06:40.")
    expect(uncited).not_to_contain_text("[1]")
    expect(uncited.get_by_role("button", name=f"View source: {FERRY_NOTES[0]}")).to_have_count(0)
    expect(conversation(page).get_by_role("button", name="Toggle 1 source")).to_have_count(0)


def test_ticking_usage_asks_the_provider_for_token_counts(page_for, builder, preset, upstream):
    page = page_for(builder, path=chat_path(preset))
    chat_on(page, preset)
    assert "stream_options" not in sent_request(page, upstream, "how full is the ferry?")

    switch_capability(page, preset, "Usage", True)

    open_chat_on(page, preset)
    request = sent_request(page, upstream, "how full is the ferry now?")
    assert request.get("stream_options") == {"include_usage": True}, request.get("stream_options")


@pytest.fixture
def image_generation_on(admin, preserve, listener) -> None:
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **serve_openai_images(listener))


def test_unticking_image_generation_takes_the_image_switch_out(
    page_for, builder, preset, image_generation_on
):
    page = page_for(builder, path=chat_path(preset))
    chat_on(page, preset)
    expect(
        open_integrations_menu(page).get_by_role("menuitemcheckbox", name="Image")
    ).to_be_visible()

    switch_capability(page, preset, "Image Generation", False)

    open_chat_on(page, preset)
    open_integrations_menu(page)
    expect(page.get_by_role("menu").get_by_role("menuitemcheckbox", name="Image")).to_have_count(0)


def test_unticking_memory_keeps_a_stored_memory_out_of_the_chat(
    page_for, builder, preset, upstream
):
    memory = unique("My boat is the Seagull, moored at")
    with builder.client() as client:
        added = client.post("/api/v1/memories/add", json={"content": memory})
    assert added.status_code == 200, added.text
    page = page_for(builder, path=chat_path(preset))
    chat_on(page, preset)
    remembered = sent_request(page, upstream, "where is my boat?")
    assert memory in str(remembered["messages"])
    assert MEMORY_TOOLS <= offered_tool_names(remembered)

    switch_capability(page, preset, "Memory", False)

    open_chat_on(page, preset)
    forgotten = sent_request(page, upstream, "where is my boat now?")
    assert memory not in str(forgotten["messages"])
    offered = offered_tool_names(forgotten)
    assert not MEMORY_TOOLS & offered, f"memory tools were still offered: {sorted(offered)}"


@pytest.fixture
def terminal(admin, preserve):
    """A terminal connection every account may use, to a fake terminal server."""
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        server.route("GET", "/openapi.json", json_answer(RUN_COMMAND_SPEC))
        # A new chat starts in the file browser's folder, as Open Terminal moves there.
        server.route(
            "POST",
            "/files/cwd",
            lambda request: json_answer({"cwd": json.loads(request.body)["path"]}),
        )
        connection = server.connection(
            name=TERMINAL_NAME, config={"access_grants": [EVERYONE_READS]}
        )
        with admin.client() as client:
            configure_terminals(client, connection)
        yield server


def terminal_menu(page: Page, label: str) -> Locator:
    """The chat's machine menu, labelled 'Machine' or for the terminal picked in it."""
    return page.get_by_role("main").get_by_role("button", name=label, exact=True)


def test_unticking_terminal_drops_the_picked_terminal_from_a_new_chat(
    page_for, builder, preset, upstream, terminal
):
    page = page_for(builder, path=chat_path(preset))
    chat_on(page, preset)
    terminal_menu(page, "Machine").click()
    page.get_by_role("menu").get_by_role("menuitemradio", name=TERMINAL_NAME).click()
    # since def1d048b a pick opens no file browser; the menu takes the terminal's name
    expect(terminal_menu(page, TERMINAL_NAME)).to_be_visible()
    assert "run_command" in offered_tool_names(sent_request(page, upstream, "list the berths"))

    switch_capability(page, preset, "Machine", False)

    open_chat_on(page, preset)
    request = sent_request(page, upstream, "list the berths again")
    offered = offered_tool_names(request)
    assert "run_command" not in offered, (
        f"the model was still handed the terminal: {sorted(offered)}"
    )
    expect(terminal_menu(page, "Machine")).to_be_visible()
    expect(
        terminal_menu(page, TERMINAL_NAME), "the new chat kept the picked terminal"
    ).to_have_count(0)


@pytest.fixture
def default_feature_capabilities_on(admin, preserve):
    """Web search and image generation on globally, so since 98f23b17a (#32963) their default
    feature toggles show: a default feature lists only a capability whose global feature is on."""
    preserve(IMAGES_CONFIG, RETRIEVAL_CONFIG)
    with admin.client() as client:
        save_image_settings(client, ENABLE_IMAGE_GENERATION=True)
        save_web_settings(client, ENABLE_WEB_SEARCH=True)


def test_an_unticked_capability_is_not_offered_as_a_default_feature(
    page_for, builder, preset, default_feature_capabilities_on
):
    page = page_for(builder, path=editor_path(preset))
    editor = model_editor(page, preset)
    expect(default_feature(editor, "Web Search")).to_be_visible()
    expect(default_feature(editor, "Image Generation")).to_be_visible()

    set_checkbox(editor, "Features", "Web Search", False)

    expect(default_feature(editor, "Web Search")).to_have_count(0)
    expect(default_feature(editor, "Image Generation")).to_be_visible()


TASK_SWITCHES = {
    "Title Generation": ("ENABLE_TITLE_GENERATION", "title_generation"),
    "Tags Generation": ("ENABLE_TAGS_GENERATION", "tags_generation"),
    "Follow Up Generation": ("ENABLE_FOLLOW_UP_GENERATION", "follow_up_generation"),
}


def run_tasks(admin, *on: str) -> None:
    """Turn the instance-wide tasks named `on` (labels) on and the other two off."""
    with admin.client() as client:
        current = client.get("/api/v1/system_model/config").json()
        saved = client.post(
            "/api/v1/system_model/config/update",
            json={**current, **{key: label in on for label, (key, _) in TASK_SWITCHES.items()}},
        )
    assert saved.status_code == 200, saved.text


def shown_task_switches(page: Page, model: dict) -> list[str]:
    editor = open_editor(page, model)
    features = switches(editor, "Features")
    expect(features.get_by_role("switch", name="Vision", exact=True)).to_be_visible()
    return [
        label
        for label in TASK_SWITCHES
        if features.get_by_role("switch", name=label, exact=True).count()
    ]


def test_the_task_switches_show_in_the_editor_only_while_the_instance_task_is_on(
    page_for, admin, builder, preset, preserve
):
    preserve("tasks")
    page = page_for(builder, path=editor_path(preset))

    run_tasks(admin)
    assert shown_task_switches(page, preset) == []

    run_tasks(admin, "Tags Generation")
    assert shown_task_switches(page, preset) == ["Tags Generation"]

    run_tasks(admin, "Title Generation", "Follow Up Generation")
    assert shown_task_switches(page, preset) == ["Title Generation", "Follow Up Generation"]

    run_tasks(admin, *TASK_SWITCHES)
    editor = open_editor(page, preset)
    assert shown_task_switches(page, preset) == list(TASK_SWITCHES)
    features = switches(editor, "Features")
    for label in TASK_SWITCHES:
        expect(features.get_by_role("switch", name=label, exact=True)).to_have_attribute(
            "aria-checked", "true"
        )


def test_unticking_a_task_switch_is_stored_on_the_model_and_shows_after_a_reload(
    page_for, admin, builder, preset, preserve
):
    preserve("tasks")
    run_tasks(admin, *TASK_SWITCHES)
    page = page_for(builder, path=editor_path(preset))

    editor = model_editor(page, preset)
    set_checkbox(editor, "Features", "Tags Generation", False)
    save(editor)

    with builder.client() as client:
        stored = client.get("/api/v1/models/model", params={"id": preset["id"]}).json()
    capabilities = stored["meta"].get("capabilities") or {}
    assert capabilities.get("tags_generation") is False, stored["meta"]
    assert capabilities.get("title_generation", True) is True, stored["meta"]
    assert capabilities.get("follow_up_generation", True) is True, stored["meta"]

    features = switches(open_editor(page, preset), "Features")
    expected = {
        "Title Generation": "true",
        "Tags Generation": "false",
        "Follow Up Generation": "true",
    }
    for label, state in expected.items():
        expect(features.get_by_role("switch", name=label, exact=True)).to_have_attribute(
            "aria-checked", state
        )
