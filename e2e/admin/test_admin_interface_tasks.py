"""Journey: the generation tasks an admin sets in Admin Settings > System Model shape the next chat.

A model picked as the External System Model is the one that writes the title, its own system prompt
included, and the System Model Parameters reach that title request while the chat itself keeps its
own. Title Generation switched on there, with a prompt of the admin's own, sends that prompt
with the first question to the model and titles the chat with its answer; switched off, the chat
keeps its first message as the title and the model is never asked. Follow Up Generation switched on
asks the model with the admin's follow-up prompt, puts its suggested questions under the reply and
pressing one asks it. Tags Generation switched on asks with the admin's tags prompt and files the
chat under the model's tags, which its tag picker lists. Autocomplete Generation switched on lets a
person who turns Prompt Autocompletion on in their own settings see the model's continuation of
what they type, and Tab takes it into the message. Retrieval Query Generation switched on asks the
model, with the admin's Query Generation Prompt, what to search a file attached to the chat for:
the status under the reply shows its queries and they are what the file is searched with; switched
off, the file is searched with the question as typed and no queries show. In Admin Settings >
Features, Context Compaction switched on, with a low token threshold and a prompt of the admin's
own, summarises a long chat on its next turn with that prompt, tells the person the context was
compacted and sends the model the summary in place of the older turns; switched off, the whole
chat is sent. Tool Permissions switched on there offers Ask for approval in the chat input menu,
switched off takes it away. Tool Search set to Structured Outputs requires a model before saving,
hides the Decisions API endpoint fields and persists its selected model, threshold and prompt across
a reload. System Model choices, parameters, per-task model overrides and Voice Mode Prompt also
survive a reload cleanly, and picking a per-task Title Generation Model overrides the External
System Model for live chat titles and resets back to Default.
Web Search Query Generation and the image and tool calling prompts only act under legacy function
calling, which this suite leaves out.

Since dev 3572930d3 these settings sit in the System Model and Features tabs, no longer in
Interface, and the user's own Interface settings are part of General.

Discriminates: passes on dev ebc6add67; in a frontend build whose Interface form sends the stored
task settings back in place of the edited ones, every generation test fails, and in one whose
form sends the stored chat settings back, the compaction and tool permission tests fail. The
tests were retargeted for 3572930d3 and pass on dev 149d7289d. In a
backend copy, with the task parameters left out of task requests the parameters test fails, with
the generated queries thrown away the switched on retrieval test fails (no queries show), with the
retrieval switch ignored the switched off one fails (the model's queries show) and with the
admin's compaction prompt ignored the switched on compaction test fails. On dev c4588285f, dropping
`SYSTEM_MODEL`, `VOICE_MODE_PROMPT_TEMPLATE` or `TOOL_SEARCH_STRUCTURED_OUTPUTS_MODEL` from the
saved config turns the reload persistence tests red. The per-task model override test passes on
dev 9b97a5ae8 and fails on 9b97a5ae8^ (no per-task model dropdowns exist and titles use the
External System Model).
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import Actor
from harness.backends import wait_until
from harness.chat_history import seed_chat
from utils.admin_settings import PENDING_CHANGES, SAVED, review_dialog, save, submit
from utils.cached_chat import attach
from utils.chat_ui import chat_input, conversation, expect_reply, open_input_menu, send
from utils.model_params import set_number
from utils.tag_picker import open_tag_picker, tag_entry
from utils.user_settings import INTERFACE_SETTINGS_PATH, interface_settings

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
TITLE_PROMPT = "Write a newspaper headline for this exchange: {{MESSAGES:END:2}}"
HEADLINE_MARKER = "Write a newspaper headline"
FOLLOW_UP_MARKER = "Offer the traveller next questions"
FOLLOW_UP_PROMPT = f"{FOLLOW_UP_MARKER} as JSON follow_ups: {{{{MESSAGES:END:2}}}}"
AUTOCOMPLETE_MARKER = "You are an autocompletion system"
TAGS_MARKER = "File this trip under travel tags"
TAGS_PROMPT = f"{TAGS_MARKER} as JSON tags: {{{{MESSAGES:END:2}}}}"
QUESTION = "When does the ferry to Hallstatt leave?"
ANSWER = "The first ferry leaves at seven."
SHELF_QUESTION = "Which shelf holds the atlas?"
SHELF_NOTES = "The atlas is kept on the top shelf of the map room."
QUERY_MARKER = "List the library searches for this request"
COMPACTION_MARKER = "Sum up the travel planning so far"
SUMMARY = "The traveller asked about three ferries."


@pytest.fixture
def tasks_restored(preserve):
    preserve("tasks", CHAT_CONFIG)


def open_admin_settings(page_for, admin: Actor, tab: str, ready_switch: str) -> Locator:
    # opened directly, so the cold load is waited out before the form's own wait starts
    page = page_for(admin, path=f"/admin/settings/{tab}")
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("switch", name=ready_switch)).to_be_visible()
    return settings


def open_task_settings(page_for, admin: Actor) -> Locator:
    return open_admin_settings(page_for, admin, "system-model", "Title Generation")


def open_feature_settings(page_for, admin: Actor) -> Locator:
    return open_admin_settings(page_for, admin, "features", "Context Compaction")


def set_switch(settings: Locator, name: str, turn_on: bool) -> None:
    # a label may carry a badge after its name
    switch = settings.get_by_role("switch", name=re.compile(rf"^{re.escape(name)}(\s|$)"))
    if (switch.get_attribute("aria-checked") == "true") != turn_on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if turn_on else "false")


def prompt_field(settings: Locator, label: str) -> Locator:
    return settings.get_by_text(label, exact=True).locator("xpath=following-sibling::div//textarea")


def set_title_generation(admin_client, turn_on: bool) -> None:
    current = admin_client.get("/api/v1/system_model/config").json()
    saved = admin_client.post(
        "/api/v1/system_model/config/update", json={**current, "ENABLE_TITLE_GENERATION": turn_on}
    )
    saved.raise_for_status()


def sidebar(page: Page) -> Locator:
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    return page.get_by_role("navigation", name="Chat history")


def requests_with(upstream, marker: str) -> list[dict]:
    return [body for body in upstream.chat_requests() if marker in str(body.get("messages"))]


def test_a_switched_on_title_generation_titles_the_chat_with_the_admins_prompt(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Title Generation", turn_on=True)
    prompt_field(settings, "Title Generation Prompt").fill(TITLE_PROMPT)
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text('{"title": "Early Ferry Confirmed"}', match=reply.answering(HEADLINE_MARKER)),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )

    send(page, QUESTION)

    expect_reply(page, ANSWER)
    expect(sidebar(page).get_by_text("Early Ferry Confirmed")).to_be_visible()
    [title_request] = requests_with(upstream, HEADLINE_MARKER)
    assert QUESTION in str(title_request["messages"])


def test_a_switched_off_title_generation_keeps_the_question_as_the_title(
    page_for, admin, make_user, upstream, tasks_restored
):
    with admin.client() as client:
        set_title_generation(client, turn_on=True)
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Title Generation", turn_on=False)
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text('{"title": "Early Ferry Confirmed"}', match=reply.answering("title")),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )

    send(page, QUESTION)

    expect_reply(page, ANSWER)
    expect(sidebar(page).get_by_text(QUESTION)).to_be_visible()
    assert [body for body in upstream.chat_requests() if not body.get("stream")] == []


def test_a_switched_on_follow_up_generation_offers_questions_that_ask_when_pressed(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Follow Up Generation", turn_on=True)
    prompt_field(settings, "Follow Up Generation Prompt").fill(FOLLOW_UP_PROMPT)
    save(settings)
    page = page_for(make_user())
    follow_up = "How long does the crossing take?"
    upstream.queue(
        reply.text(f'{{"follow_ups": ["{follow_up}"]}}', match=reply.answering(FOLLOW_UP_MARKER)),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
        reply.text("About twenty minutes.", match=reply.answering(follow_up)),
    )

    send(page, QUESTION)
    expect_reply(page, ANSWER)
    page.get_by_role("button", name=f"Follow up: {follow_up}").click()

    expect_reply(page, "About twenty minutes.")
    assert len(requests_with(upstream, FOLLOW_UP_MARKER)) >= 1


def test_a_switched_on_autocomplete_suggests_a_continuation_that_tab_accepts(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Autocomplete Generation", turn_on=True)
    save(settings)
    page = page_for(make_user(), path=INTERFACE_SETTINGS_PATH)
    personal = interface_settings(page).get_by_role("switch", name="Prompt Autocompletion")
    with page.expect_response(lambda response: "/user/settings/update" in response.url):
        personal.click()
    upstream.queue(
        reply.text('{"text": " early in the autumn."}', match=reply.answering(AUTOCOMPLETE_MARKER))
    )

    page.goto("/")
    expect(chat_input(page)).to_be_visible()
    chat_input(page).click()
    page.keyboard.type("The best time to visit Hallstatt is")
    expect(page.locator("[data-suggestion]")).to_have_attribute(
        "data-suggestion", " early in the autumn."
    )
    page.keyboard.press("Tab")

    expect(chat_input(page)).to_have_text(
        "The best time to visit Hallstatt is early in the autumn."
    )
    assert "Hallstatt" in str(requests_with(upstream, AUTOCOMPLETE_MARKER)[-1]["messages"])


def test_a_switched_on_tags_generation_files_the_chat_under_the_models_tags(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Tags Generation", turn_on=True)
    prompt_field(settings, "Tags Generation Prompt").fill(TAGS_PROMPT)
    save(settings)
    asker = make_user()
    page = page_for(asker)
    upstream.queue(
        reply.text('{"tags": ["Ferries", "Lake travel"]}', match=reply.answering(TAGS_MARKER)),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )

    send(page, QUESTION)
    expect_reply(page, ANSWER)
    expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
    chat_id = page.url.rsplit("/", 1)[-1]
    # the tags are filed after the reply, and the menu reads them once, as it opens
    with asker.client() as client:
        filed = wait_until(lambda: len(client.get(f"/api/v1/chats/{chat_id}/tags").json()) == 2, 30)
    assert filed, "the chat was never filed under the model's two tags"
    picker = open_tag_picker(page)

    expect(tag_entry(picker, "Ferries")).to_have_attribute("aria-checked", "true")
    expect(tag_entry(picker, "Lake travel")).to_have_attribute("aria-checked", "true")


@pytest.fixture
def scribe(admin):
    """A public preset with a system prompt of its own, to pick as the task model."""
    form = {
        "id": f"scribe-{uuid.uuid4().hex[:8]}",
        "name": f"Scribe {uuid.uuid4().hex[:6]}",
        "base_model_id": "mock-model",
        "meta": {},
        "params": {"system": "You are the harbour scribe."},
        "access_grants": [{"principal_type": "user", "principal_id": "*", "permission": "read"}],
    }
    with admin.client() as client:
        client.post("/api/v1/models/create", json=form).raise_for_status()
    yield form
    with admin.client() as client:
        client.post("/api/v1/models/model/delete", json={"id": form["id"]})


def test_the_external_task_model_writes_the_title(
    page_for, admin, make_user, upstream, tasks_restored, scribe
):
    with admin.client() as client:
        set_title_generation(client, turn_on=True)
    settings = open_task_settings(page_for, admin)
    task_model = settings.get_by_text("External System Model", exact=True)
    task_model.locator("xpath=following-sibling::div//select").select_option(label=scribe["name"])
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text('{"title": "Scribe Title"}', match=reply.answering("Generate a concise")),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )

    send(page, QUESTION)
    expect_reply(page, ANSWER)
    expect(sidebar(page).get_by_text("Scribe Title")).to_be_visible()

    [title_request] = requests_with(upstream, "Generate a concise")
    assert "You are the harbour scribe." in str(title_request["messages"])
    [chat_request] = [body for body in upstream.chat_requests() if body.get("stream")]
    assert "harbour scribe" not in str(chat_request["messages"])


def test_task_model_parameters_reach_the_title_request_and_not_the_chat(
    page_for, admin, make_user, upstream, tasks_restored
):
    with admin.client() as client:
        set_title_generation(client, turn_on=True)
    settings = open_task_settings(page_for, admin)
    settings.get_by_role("button", name="System Model Parameters").click()
    set_number(settings, "Temperature", "0.15")
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text('{"title": "Cool Ferry Title"}', match=reply.answering("Generate a concise")),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )

    send(page, QUESTION)
    expect_reply(page, ANSWER)
    expect(sidebar(page).get_by_text("Cool Ferry Title")).to_be_visible()

    [title_request] = requests_with(upstream, "Generate a concise")
    assert title_request.get("temperature") == 0.15
    [chat_request] = [body for body in upstream.chat_requests() if body.get("stream")]
    assert chat_request.get("temperature") != 0.15


def embedded_texts(upstream) -> str:
    return str([entry.body for entry in upstream.requests_to("/embeddings")])


def ask_about_the_upload(page: Page) -> None:
    attach(page, "library.txt", SHELF_NOTES)
    expect(page.get_by_role("button", name="library.txt")).to_be_visible()
    send(page, SHELF_QUESTION)
    expect_reply(page, "The top shelf.")
    page.get_by_role("button", name="Toggle status history").first.click()


@pytest.mark.usefixtures("file_context_on", "chunked_retrieval")
def test_a_switched_on_retrieval_query_generation_searches_the_upload_with_the_models_queries(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Retrieval Query Generation", turn_on=True)
    prompt_field(settings, "Query Generation Prompt").fill(
        f"{QUERY_MARKER}: {{{{MESSAGES:END:2}}}}"
    )
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text('{"queries": ["map room atlas shelf"]}', match=reply.answering(QUERY_MARKER)),
        reply.text("The top shelf.", match=reply.answering(SHELF_QUESTION)),
    )

    ask_about_the_upload(page)

    expect(conversation(page).get_by_text("map room atlas shelf")).to_be_visible()
    [query_request] = requests_with(upstream, QUERY_MARKER)
    assert SHELF_QUESTION in str(query_request["messages"])
    assert "map room atlas shelf" in embedded_texts(upstream)


@pytest.mark.usefixtures("file_context_on", "chunked_retrieval")
def test_a_switched_off_retrieval_query_generation_searches_the_upload_with_the_question(
    page_for, admin, make_user, upstream, tasks_restored
):
    with admin.client() as client:
        current = client.get("/api/v1/system_model/config").json()
        client.post(
            "/api/v1/system_model/config/update",
            json={**current, "ENABLE_RETRIEVAL_QUERY_GENERATION": True},
        ).raise_for_status()
    settings = open_task_settings(page_for, admin)
    set_switch(settings, "Retrieval Query Generation", turn_on=False)
    save(settings)
    page = page_for(make_user())
    upstream.queue(
        reply.text(
            '{"queries": ["map room atlas shelf"]}', match=reply.answering("search queries")
        ),
        reply.text("The top shelf.", match=reply.answering(SHELF_QUESTION)),
    )

    ask_about_the_upload(page)

    expect(conversation(page).get_by_text("Querying")).to_be_visible()
    expect(conversation(page).get_by_text("map room atlas shelf")).to_have_count(0)
    assert [body for body in upstream.chat_requests() if not body.get("stream")] == []
    assert SHELF_QUESTION in embedded_texts(upstream)


def number_field(settings: Locator, label: str) -> Locator:
    return settings.get_by_text(label, exact=True).locator("xpath=following-sibling::div//input")


def set_compaction(admin_client, turn_on: bool) -> None:
    current = admin_client.get(CHAT_CONFIG[0]).json()
    saved = admin_client.post(
        CHAT_CONFIG[1],
        json={
            **current,
            "ENABLE_CONTEXT_COMPACTION": turn_on,
            "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 50,
            "CONTEXT_COMPACTION_TOKEN_CAP": 50,
        },
    )
    saved.raise_for_status()


def open_long_chat(page_for, account: Actor) -> Page:
    """A page on a chat of three long turns, far past a threshold of 50 tokens."""
    turns = []
    for number in range(1, 4):
        turns.append({"role": "user", "content": f"ferry question {number} " + "q" * 400})
        turns.append({"role": "assistant", "content": f"ferry answer {number} " + "a" * 400})
    with account.client() as client:
        chat_id, _ = seed_chat(client, turns)
    page = page_for(account, path=f"/c/{chat_id}")
    expect(conversation(page).get_by_text("ferry answer 3", exact=False)).to_be_visible()
    return page


def streamed_requests(upstream) -> list[dict]:
    return [body for body in upstream.chat_requests() if body.get("stream")]


def test_a_switched_on_context_compaction_summarises_a_long_chat_with_the_admins_prompt(
    page_for, admin, make_user, upstream, tasks_restored
):
    settings = open_feature_settings(page_for, admin)
    set_switch(settings, "Context Compaction", turn_on=True)
    number_field(settings, "Token Threshold").fill("50")
    number_field(settings, "Token Cap").fill("50")
    prompt_field(settings, "Context Compaction Prompt").fill(
        f"{COMPACTION_MARKER}: {{{{COMPACTED_MESSAGES}}}}"
    )
    save(settings)
    page = open_long_chat(page_for, make_user())
    upstream.queue(
        reply.text(SUMMARY, match=reply.answering(COMPACTION_MARKER)),
        reply.text("The last ferry leaves at nine.", match=reply.answering("ferry question 4")),
    )

    send(page, "ferry question 4")

    expect_reply(page, "The last ferry leaves at nine.")
    expect(page.get_by_text("Context compacted")).to_be_visible()
    [summary_request] = requests_with(upstream, COMPACTION_MARKER)
    assert "ferry question 1" in str(summary_request["messages"])
    [chat_request] = streamed_requests(upstream)
    assert SUMMARY in str(chat_request["messages"])
    assert "ferry question 1" not in str(chat_request["messages"])


def test_a_switched_off_context_compaction_sends_the_whole_long_chat(
    page_for, admin, make_user, upstream, tasks_restored
):
    with admin.client() as client:
        set_compaction(client, turn_on=True)
    settings = open_feature_settings(page_for, admin)
    set_switch(settings, "Context Compaction", turn_on=False)
    save(settings)
    page = open_long_chat(page_for, make_user())
    upstream.queue(
        reply.text(SUMMARY, match=lambda body: not body.get("stream")),
        reply.text("The last ferry leaves at nine.", match=reply.answering("ferry question 4")),
    )

    send(page, "ferry question 4")

    expect_reply(page, "The last ferry leaves at nine.")
    [chat_request] = streamed_requests(upstream)
    assert "ferry question 1" in str(chat_request["messages"])
    assert SUMMARY not in str(chat_request["messages"])
    expect(page.get_by_text("Context compacted")).to_have_count(0)


def tool_permissions_offered(page_for, account: Actor) -> Locator:
    return open_input_menu(page_for(account)).get_by_role("menuitem", name="Tool Permissions")


def test_switching_tool_permissions_on_offers_approval_in_the_chat_input_menu(
    page_for, admin, make_user, tasks_restored
):
    expect(tool_permissions_offered(page_for, make_user())).to_have_count(0)
    settings = open_feature_settings(page_for, admin)
    set_switch(settings, "Tool Permissions", turn_on=True)
    save(settings)

    offered = tool_permissions_offered(page_for, make_user())

    offered.click()
    expect(offered.page.get_by_role("menuitemradio", name="Ask for approval")).to_be_visible()


def test_switching_tool_permissions_off_takes_approval_out_of_the_chat_input_menu(
    page_for, admin, make_user, tasks_restored
):
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        client.post(
            CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True}
        ).raise_for_status()
    expect(tool_permissions_offered(page_for, make_user())).to_be_visible()
    settings = open_feature_settings(page_for, admin)
    set_switch(settings, "Tool Permissions", turn_on=False)
    save(settings)

    expect(tool_permissions_offered(page_for, make_user())).to_have_count(0)


def test_system_model_settings_save_and_persist_across_reload(
    page_for, admin, tasks_restored, scribe
):
    voice_prompt = "Speak clearly and answer in one sentence."
    settings = open_task_settings(page_for, admin)
    expect(
        settings.get_by_role("tab", name="System Model", exact=True, selected=True)
    ).to_be_visible()

    settings.get_by_label("Local System Model", exact=True).select_option(label=scribe["name"])
    settings.get_by_label("External System Model", exact=True).select_option(label=scribe["name"])
    settings.get_by_role("button", name="System Model Parameters").click()
    set_number(settings, "Temperature", "0.25")
    set_switch(settings, "Voice Mode Prompt", turn_on=True)
    prompt_field(settings, "Prompt Template").fill(voice_prompt)
    save(settings)

    with admin.client() as client:
        stored = client.get("/api/v1/system_model/config").json()
    assert stored["SYSTEM_MODEL"] == scribe["id"], stored
    assert stored["SYSTEM_MODEL_EXTERNAL"] == scribe["id"], stored
    assert stored["SYSTEM_MODEL_PARAMS"].get("temperature") == 0.25, stored
    assert stored["ENABLE_VOICE_MODE_PROMPT"] is True, stored
    assert stored["VOICE_MODE_PROMPT_TEMPLATE"] == voice_prompt, stored

    settings.page.reload()
    reloaded = settings.page.get_by_role("dialog")
    expect(reloaded.get_by_role("switch", name="Title Generation")).to_be_visible()
    expect(reloaded.get_by_label("Local System Model", exact=True)).to_have_value(scribe["id"])
    expect(reloaded.get_by_label("External System Model", exact=True)).to_have_value(scribe["id"])
    reloaded.get_by_role("button", name="System Model Parameters").click()
    expect(
        reloaded.get_by_text("Temperature", exact=True)
        .locator("xpath=ancestor::div[.//input][1]")
        .get_by_role("spinbutton")
    ).to_have_value("0.25")
    expect(reloaded.get_by_role("switch", name="Voice Mode Prompt")).to_be_checked()
    expect(prompt_field(reloaded, "Prompt Template")).to_have_value(voice_prompt)
    expect(reloaded.get_by_role("button", name=PENDING_CHANGES)).to_have_count(0)


def test_per_task_model_override_saves_reloads_routes_titles_and_resets_to_default(
    page_for, admin, make_user, upstream, tasks_restored, scribe
):
    settings = open_task_settings(page_for, admin)
    expect(settings.get_by_label("Query Generation Model", exact=True)).to_have_value("")

    for switch_name, model_label in (
        ("Title Generation", "Title Generation Model"),
        ("Follow Up Generation", "Follow Up Generation Model"),
        ("Tags Generation", "Tags Generation Model"),
        ("Autocomplete Generation", "Autocomplete Generation Model"),
    ):
        set_switch(settings, switch_name, turn_on=True)
        expect(settings.get_by_label(model_label, exact=True)).to_have_value("")

    for switch_name in ("Follow Up Generation", "Tags Generation", "Autocomplete Generation"):
        set_switch(settings, switch_name, turn_on=False)

    settings.get_by_label("External System Model", exact=True).select_option(value="mock-model")
    settings.get_by_label("Title Generation Model", exact=True).select_option(label=scribe["name"])
    settings.get_by_label("Query Generation Model", exact=True).select_option(label=scribe["name"])

    expect(settings.get_by_role("button", name=PENDING_CHANGES)).to_be_visible()
    settings.get_by_role("button", name="Save", exact=True).click()
    dialog = review_dialog(settings.page)
    expect(dialog).to_be_visible()
    expect(dialog.get_by_text("Title Generation Model")).to_be_visible()
    expect(dialog.get_by_text("Query Generation Model")).to_be_visible()
    dialog.get_by_role("button", name="Save", exact=True).click()
    expect(dialog).to_be_hidden()
    expect(settings.page.get_by_text(SAVED).first).to_be_visible()
    expect(settings.get_by_role("button", name=PENDING_CHANGES)).to_have_count(0)

    with admin.client() as client:
        stored = client.get("/api/v1/system_model/config").json()
    assert stored["TITLE_GENERATION_MODEL"] == scribe["id"], stored
    assert stored["QUERY_GENERATION_MODEL"] == scribe["id"], stored

    settings.page.reload()
    reloaded = settings.page.get_by_role("dialog")
    expect(reloaded.get_by_role("switch", name="Title Generation")).to_be_checked()
    expect(reloaded.get_by_label("Title Generation Model", exact=True)).to_have_value(scribe["id"])
    expect(reloaded.get_by_label("Query Generation Model", exact=True)).to_have_value(scribe["id"])
    expect(reloaded.get_by_role("button", name=PENDING_CHANGES)).to_have_count(0)

    user_page = page_for(make_user())
    upstream.queue(
        reply.text(
            '{"title": "Per-Task Scribe Title"}', match=reply.answering("Generate a concise")
        ),
        reply.text(ANSWER, match=reply.answering(QUESTION)),
    )
    send(user_page, QUESTION)
    expect_reply(user_page, ANSWER)
    expect(sidebar(user_page).get_by_text("Per-Task Scribe Title")).to_be_visible()

    [title_request] = requests_with(upstream, "Generate a concise")
    assert "You are the harbour scribe." in str(title_request["messages"]), title_request
    [chat_request] = streamed_requests(upstream)
    assert "harbour scribe" not in str(chat_request["messages"]), chat_request

    reloaded.get_by_label("Title Generation Model", exact=True).select_option(label="Default")
    reloaded.get_by_label("Query Generation Model", exact=True).select_option(label="Default")
    save(reloaded)

    with admin.client() as client:
        reset_stored = client.get("/api/v1/system_model/config").json()
    assert reset_stored["TITLE_GENERATION_MODEL"] == "", reset_stored
    assert reset_stored["QUERY_GENERATION_MODEL"] == "", reset_stored

    reloaded.page.reload()
    after_reset = reloaded.page.get_by_role("dialog")
    expect(after_reset.get_by_role("switch", name="Title Generation")).to_be_checked()
    expect(after_reset.get_by_label("Title Generation Model", exact=True)).to_have_value("")
    expect(after_reset.get_by_label("Query Generation Model", exact=True)).to_have_value("")
    expect(after_reset.get_by_role("button", name=PENDING_CHANGES)).to_have_count(0)


def test_tool_search_structured_outputs_requires_a_model_then_saves_and_persists_across_reload(
    page_for, admin, preserve, tasks_restored, scribe
):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        client.post(
            CHAT_CONFIG[1],
            json={
                **current,
                "ENABLE_TOOL_PERMISSIONS": False,
                "ENABLE_TOOL_SEARCH": False,
                "TOOL_SEARCH_ENGINE": "bm25",
                "TOOL_SEARCH_STRUCTURED_OUTPUTS_MODEL": "",
            },
        ).raise_for_status()

    custom_prompt = "Rate whether each tool helps answer the user's request."
    settings = open_feature_settings(page_for, admin)
    set_switch(settings, "Tool Search", turn_on=True)
    engine = settings.get_by_label("Search engine", exact=True)
    engine.select_option(label="Structured Outputs")

    expect(settings.get_by_label("API Base URL", exact=True)).to_have_count(0)
    expect(settings.get_by_label("API Key", exact=True)).to_have_count(0)
    model_select = settings.get_by_label("Model", exact=True)
    expect(model_select).to_be_visible()
    expect(model_select).to_have_value("")

    submit(settings)
    expect(
        settings.page.get_by_text("Structured Outputs search requires a model.").first
    ).to_be_visible()
    with admin.client() as client:
        refused = client.get(CHAT_CONFIG[0]).json()
    assert refused["TOOL_SEARCH_ENGINE"] == "bm25", refused

    model_select.select_option(label=scribe["name"])
    settings.get_by_label("Relevance threshold", exact=True).fill("0.72")
    settings.get_by_label("Prompt", exact=True).fill(custom_prompt)
    save(settings)

    with admin.client() as client:
        stored = client.get(CHAT_CONFIG[0]).json()
    assert stored["ENABLE_TOOL_SEARCH"] is True, stored
    assert stored["TOOL_SEARCH_ENGINE"] == "structured_outputs", stored
    assert stored["TOOL_SEARCH_STRUCTURED_OUTPUTS_MODEL"] == scribe["id"], stored
    assert stored["TOOL_SEARCH_DECISIONS_THRESHOLD"] == 0.72, stored
    assert stored["TOOL_SEARCH_DECISIONS_PROMPT"] == custom_prompt, stored

    settings.page.reload()
    reloaded = settings.page.get_by_role("dialog")
    expect(reloaded.get_by_role("switch", name="Context Compaction")).to_be_visible()
    expect(reloaded.get_by_role("switch", name=re.compile(r"^Tool Search(\s|$)"))).to_be_checked()
    expect(reloaded.get_by_label("Search engine", exact=True)).to_have_value("structured_outputs")
    expect(reloaded.get_by_label("Model", exact=True)).to_have_value(scribe["id"])
    expect(reloaded.get_by_label("Relevance threshold", exact=True)).to_have_value("0.72")
    expect(reloaded.get_by_label("Prompt", exact=True)).to_have_value(custom_prompt)
    expect(reloaded.get_by_label("API Base URL", exact=True)).to_have_count(0)
    expect(reloaded.get_by_label("API Key", exact=True)).to_have_count(0)
    expect(reloaded.get_by_role("button", name=PENDING_CHANGES)).to_have_count(0)
