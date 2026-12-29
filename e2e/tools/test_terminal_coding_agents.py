"""Journey: a person picks a terminal, picks its coding agent as the model and chats with it.

New on dev for 0.13.1 (6ef26be29 and follow-ups, 1ef75436f, 72d52d2cd, titled `refac`). Picking
a terminal in the chat's Terminal menu adds that terminal's installed agents to the model
selector; the agent's answer shows in the chat and stays after a reload, and the reopened chat
continues with the same agent. A permission request shows Allow and Deny, a question shows the
question card, and an agent's error shows on the reply. An agent reply is tried again on a fork of
the agent's conversation, so Regenerate warns that file changes are not undone and an edited
question offers Send (c82ceaf1f); Continue Response and Save As Copy stay off. A reply
should keep the agent's name once its terminal is gone; on dev it shows the raw `agent:` id after
a reload, as the stored reply never carries the name (open-webui/open-webui#33879), so that
test stays red until its fix (branch fix/agent-reply-keeps-name) merges. The agent is
`harness/fake_acp_agent.py`, run by a real Open Terminal.

Discriminates: the other tests pass on dev f659c0d12. In a backend copy whose agent discovery
returns no models every test fails at the model selector. The try-again test passes on the dev
c82ceaf1f build and fails on the c82884453 build, whose agent replies offer no Regenerate. The
name test fails on dev 1fc5b8f6d and passes on fix/agent-reply-keeps-name (the reloaded reply
shows the raw id without the fix).

Once the agent's terminal is gone, its chat and a new chat take the default model, also when the
person had the agent as their default model (#33843, #33860, #35006). In the saved chat the gone
terminal stays picked as "Unavailable machine" (#37351, fix feaa1e9de8), a message sent with it
says so, and once it is cleared the next message goes to the default model. Since 6386ef795a a new
chat on `/` opens directly on the default model with no "Unavailable machine" blocker and answers
directly.
That test passes on dev e8c0ad85e and on fix feaa1e9de8; it fails on dev cbfec02ec0 (the saved
chat hides "Unavailable machine", #37351) and on a frontend build of e8c0ad85e with the #33843 and
#35006 fixes undone (no model is selected).

Three more journeys. A Codex model brings its reasoning efforts as a model control: the chat
input shows it with the model's default, and a pick reaches the agent's turn (the agent is
`harness/fake_native_agent.py`). A new chat in a folder with a default terminal and working
directory offers the agents the terminal lists for that directory, where a chat outside the
folder gets those of the terminal's own (the terminal is the fake of `harness/agent_carrier.py`,
which lists a different agent per directory). And an agent model cannot be edited or built on:
its entry in the model selector has no Edit, and the workspace's model editor does not offer it
as a base model, while it offers and edits the provider's model.
Discriminates: these three pass on the dev c15f28649 build. The effort test fails in a backend
copy that builds no model controls from the catalog (no Model controls row); the folder test
fails in a backend copy whose `/api/models` does not pass the directory on (the folder's chat is
offered the agent of the terminal's own directory). The folder test was red on dev 53d741157:
since 06b47d455 the folder page sends a new chat from a tab beside it, and that tab took the
default model in place of the picked agent model (it passes on dev d74882eee and 22fbeabe5; finding
`open-webui-folder-page-agent-model-dropped`). The edit and base model test fails on a
frontend build with the `terminal` checks of the model item menu and the base model list undone.

A folder on a machine opens its chat at once and answers with the default model while the
machine has not yet listed the agents for the folder's directory (f5e941ff9a, #36628). Its test
holds that listing until the end; it passes on the dev 929085ab4 build and is red on that build
with the folder page waiting for the listing again (no chat input).

A Pi agent model pinned to the sidebar opens a new chat on that model (#34168, PR #34171). The
test passes on the dev 485103cde build and fails in a backend copy that URL-quotes the model name
in the id again (the chat opens on "Select a model").

In Auto (0.13.4), picked in the message input's Tool Permissions, Codex runs a routine command with
its own review and the person answers only what it escalates: the reply shows the routine command
as run with its output and a single request, which names the risky command once opened, and its
Allow reaches Codex. Discriminates: passes on the dev f80a4f782 build with Open Terminal 0.18.1;
fails with a backend copy that starts the agent as for Ask whatever the chat's mode (the routine
command waits for the person in place of running).

Coding agent chats started in a folder or a chat tab save initially as "New Chat" so after the
first reply their title shortens to 50 characters when title generation is off and gets replaced by
the generated title when automatic title generation is on (#37107, fix de56a614d0 / #37112).
Discriminates: passes on dev 329d62a727; fails before de56a614d0 (the folder or chat tab saves the
full first message as the title and skips shortening and title generation).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.agent_carrier import agent, catalog, serving_agents
from harness.coding_agent import FAST, connect_agent_terminal
from harness.fake_acp_agent import (
    REFUSAL,
    RISKY,
    ROUTINE,
    ROUTINE_OUTPUT,
    SELF_APPROVED,
    escalation_answer,
)
from harness.listener import json_answer
from harness.plain_http import loopback_url
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from harness.upstream import MOCK_MODEL_ID
from utils.browser_session import session_token
from utils.cached_chat import choose_terminal
from utils.chat_controls import choose_model_control, model_control_row
from utils.chat_surface import (
    ChatSurface,
    main_chat,
    open_chat_tab_from,
    open_sidebar,
    show_the_folders_chat,
    start_on_folder_page,
)
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    conversation,
    expect_reply,
    last_reply,
    send,
    set_tool_approval_mode,
)
from utils.model_selector import model_options, model_search, select_model
from utils.reply_steps import open_step, open_steps
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
TOOL_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Open Terminal", "version": "1"},
    "paths": {
        "/files/cwd": {
            "get": {"operationId": "get_cwd", "responses": {"200": {"description": "The folder"}}}
        }
    },
}
AGENT_NAME = f"opencode/{FAST}"


@pytest.fixture
def agent_chat(page_for, make_user, admin, preserve, agent_terminal):
    """A chat page of a fresh account with the agent terminal picked and its agent selected."""
    preserve(TERMINAL_SERVERS_CONFIG)

    def open_chat(**fields) -> Page:
        person = make_user()
        name = f"Agent box {uuid.uuid4().hex[:6]}"
        connect_agent_terminal(admin, agent_terminal, person, name=name, **fields)
        page = page_for(person)
        choose_terminal(page, name)
        select_model(page, AGENT_NAME)
        expect(page.get_by_role("button", name=re.compile("Selected model"))).to_contain_text(
            AGENT_NAME
        )
        return page

    return open_chat


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, saved.text


@pytest.fixture
def auto_permissions_on(admin, preserve) -> None:
    """Tool Permissions with Auto offered, reviewed by the default engine."""
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        changes = {
            "ENABLE_TOOL_PERMISSIONS": True,
            "ENABLE_TOOL_PERMISSIONS_AUTO": True,
            "TOOL_PERMISSIONS_AUTO_ENGINE": "",
        }
        saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
    assert saved.status_code == 200, saved.text


def _whole_message(page: Page, inside: Locator) -> Locator:
    """The last message holding `inside` (found within each message), with its name and buttons."""
    return conversation(page).get_by_role("listitem").filter(has=inside).last


def _wait_until_saved(page: Page) -> None:
    """The reply is on screen before it is stored; wait for the chat's own page to be done."""
    page.wait_for_url(re.compile(r"/c/[^/?#]+"), timeout=REPLY_TIMEOUT_MS)
    expect(page.get_by_role("button", name="Stop")).to_have_count(0, timeout=REPLY_TIMEOUT_MS)


def test_the_picked_terminals_agent_answers_and_the_reopened_chat_continues_with_it(agent_chat):
    page = agent_chat()
    prompt = f"hello agent {uuid.uuid4().hex[:6]}"

    send(page, prompt)
    expect_reply(page, f"Agent heard: {prompt} [model {FAST},")
    _wait_until_saved(page)
    page.reload()
    expect(last_reply(page)).to_contain_text(f"Agent heard: {prompt}", timeout=REPLY_TIMEOUT_MS)
    expect(chat_input(page)).to_be_visible()
    send(page, "and once more")
    expect_reply(page, "Agent heard: and once more [model")


def test_an_agent_reply_is_tried_again_with_a_warning_but_never_continued_or_copied(agent_chat):
    page = agent_chat()

    send(page, "branch me")
    expect_reply(page, "Agent heard: branch me")
    _wait_until_saved(page)

    answer = _whole_message(page, page.locator(".chat-assistant"))
    expect(answer.get_by_label("Edit", exact=True)).to_have_count(1)
    expect(answer.get_by_label("Continue Response", exact=True)).to_have_count(0)
    answer.hover()
    # a new try forks the agent's own conversation; what it changed on disk stays changed
    tooltip_button(answer, "Regenerate (file changes are not undone)").click()
    page.get_by_role("menu").get_by_role("menuitem", name="Try Again").click()
    expect(conversation(page).get_by_text("2/2")).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(last_reply(page)).to_contain_text("Agent heard:", timeout=REPLY_TIMEOUT_MS)
    expect(page.get_by_role("button", name="Stop")).to_have_count(0, timeout=REPLY_TIMEOUT_MS)

    answer = _whole_message(page, page.locator(".chat-assistant"))
    answer.hover()
    answer.get_by_label("Edit", exact=True).click()
    expect(answer.get_by_role("button", name="Save", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Save As Copy")).to_have_count(0)
    answer.get_by_role("button", name="Cancel", exact=True).click()

    # the question is the chat's first message; editing turns its text into a text box
    question = conversation(page).get_by_role("listitem").first
    question.hover()
    question.get_by_label("Edit", exact=True).click()
    expect(question.get_by_role("button", name="Save", exact=True)).to_be_visible()
    expect(question.get_by_role("button", name="Send", exact=True)).to_be_visible()


def test_an_agent_reply_keeps_the_agents_name_once_its_terminal_is_gone(agent_chat, admin):
    """Red on dev f659c0d12: the reopened reply shows the raw `agent:` model id.

    The page keeps the name it showed only in its own memory; the stored reply never carries it.
    open-webui/open-webui#33879; fixed on branch fix/agent-reply-keeps-name.
    """
    page = agent_chat()

    send(page, "who are you?")
    expect_reply(page, "Agent heard: who are you?")
    _wait_until_saved(page)
    expect(
        _whole_message(page, page.locator(".chat-assistant")).get_by_role(
            "heading", name=AGENT_NAME
        )
    ).to_be_visible()
    with admin.client() as client:
        configure_terminals(client)
    page.reload()

    expect(last_reply(page)).to_contain_text("Agent heard: who are you?", timeout=REPLY_TIMEOUT_MS)
    answer = _whole_message(page, page.locator(".chat-assistant"))
    expect(answer.get_by_role("heading", name=AGENT_NAME, exact=True)).to_be_visible()


def _selected_model(page: Page) -> Locator:
    return page.get_by_role("button", name=re.compile("Selected model"))


def test_once_the_agents_terminal_is_gone_its_chat_and_a_new_chat_take_the_default_model(
    agent_chat, admin, upstream
):
    """Regression (open-webui#35006, #37351): once the gone terminal stayed picked as unavailable,
    the chat and a new chat opened on "Select a model" (b9e9857b1), and with folders enabled the
    saved chat hid "Unavailable machine" (cbfec02ec0, fixed by feaa1e9de8). Since 6386ef795a a new
    chat on `/` leaves the gone machine unpicked and answers directly on the default model."""
    page = agent_chat()
    send(page, "remember me")
    expect_reply(page, "Agent heard: remember me")
    _wait_until_saved(page)
    chat_url = page.url
    token = session_token(page)
    stored = page.request.get(
        loopback_url(chat_url, f"/api/v1/chats/{chat_url.rsplit('/c/', 1)[1]}"),
        headers={"Authorization": f"Bearer {token}"},
    ).json()["chat"]
    [agent_model] = stored["models"]
    saved = page.request.post(
        loopback_url(chat_url, "/api/v1/users/user/settings/update"),
        headers={"Authorization": f"Bearer {token}"},
        data={"ui": {"models": [agent_model]}},
    )
    assert saved.ok, saved.text()
    with admin.client() as client:
        configure_terminals(client)

    unavailable = page.get_by_role("main").get_by_role(
        "button", name="Unavailable machine", exact=True
    )
    page.reload()
    expect(last_reply(page)).to_contain_text("Agent heard: remember me", timeout=REPLY_TIMEOUT_MS)
    expect(_selected_model(page)).to_contain_text(MOCK_MODEL_ID)
    expect(_selected_model(page)).not_to_contain_text(AGENT_NAME)
    expect(unavailable).to_be_visible()

    # Opening `/` while localStorage still holds the gone machine starts unpicked (6386ef795a).
    page.goto("/")
    expect(chat_input(page)).to_be_visible()
    expect(_selected_model(page)).to_contain_text(MOCK_MODEL_ID)
    expect(_selected_model(page)).not_to_contain_text(AGENT_NAME)
    expect(unavailable).to_have_count(0)
    new_question = f"fresh chat {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.text("Fresh chat on the default model.", match=reply.answering(new_question))
    )
    send(page, new_question)
    expect_reply(page, "Fresh chat on the default model.")

    # In the saved chat, the gone machine blocks sends until cleared via "Unavailable machine".
    page.goto(chat_url)
    expect(last_reply(page)).to_contain_text("Agent heard: remember me", timeout=REPLY_TIMEOUT_MS)
    expect(_selected_model(page)).to_contain_text(MOCK_MODEL_ID)
    expect(unavailable).to_be_visible()
    send(page, f"still there {uuid.uuid4().hex[:6]}")
    expect(last_reply(page)).to_contain_text("Machine unavailable", timeout=REPLY_TIMEOUT_MS)

    unavailable.click()
    page.get_by_role("menu").get_by_role("menuitemradio", name="Unavailable machine").click()
    expect(unavailable).to_have_count(0)
    question = f"hello again {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Back on the default model.", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Back on the default model.")


def test_an_agent_permission_request_is_allowed_from_the_chat(agent_chat, tool_approval_on):
    page = agent_chat()
    set_tool_approval_mode(page, "Ask for approval")

    send(page, "[permission] clean the build")
    allow = conversation(page).get_by_role("button", name="Allow", exact=True)
    expect(allow).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
    allow.click()

    expect_reply(page, "Permission outcome: allow-it")


def test_an_agent_permission_request_can_be_denied_from_the_chat(agent_chat, tool_approval_on):
    page = agent_chat()
    set_tool_approval_mode(page, "Ask for approval")

    send(page, "[permission] clean the build")
    deny = conversation(page).get_by_role("button", name="Deny", exact=True)
    expect(deny).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
    deny.click()

    expect_reply(page, "Permission outcome: deny-it")


def test_in_auto_codex_runs_routine_commands_itself_and_the_person_answers_only_its_escalation(
    page_for, make_user, admin, preserve, native_agent_terminal, auto_permissions_on
):
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    connect_agent_terminal(admin, native_agent_terminal, person, name=name)
    page = page_for(person)
    choose_terminal(page, name)
    select_model(page, "codex/codex-fake")
    set_tool_approval_mode(page, "Auto")

    send(page, f"[escalate] tidy up {uuid.uuid4().hex[:6]}")
    allow = conversation(page).get_by_role("button", name="Allow", exact=True)
    expect(allow).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
    waiting = last_reply(page)
    open_steps(waiting, "Ran 1 command")
    routine = open_step(waiting, f"Ran {ROUTINE}")
    expect(routine).to_contain_text(ROUTINE_OUTPUT.strip())
    request = open_step(waiting, "Allow agent_tool?")
    expect(request).to_contain_text(RISKY)
    request.get_by_role("button", name="Allow", exact=True).click()

    expect_reply(page, escalation_answer(SELF_APPROVED, "accept"))
    expect(allow).to_have_count(0)


def test_an_agent_question_is_answered_on_its_card(agent_chat):
    page = agent_chat()

    send(page, "[ask] style the button")
    question = page.get_by_text("Which colour should the button be?")
    expect(question).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    card = page.locator("section", has=question)
    card.get_by_role("button", name=re.compile(r"^amber\b")).click()

    expect_reply(page, "Colour answer: amber")


def test_an_agent_error_shows_on_the_reply(agent_chat):
    page = agent_chat()

    send(page, "[refuse] do it")

    expect(last_reply(page)).to_contain_text(REFUSAL, timeout=REPLY_TIMEOUT_MS)


def test_a_codex_models_reasoning_effort_is_picked_in_the_chat_and_reaches_the_agent(
    page_for, make_user, admin, preserve, native_agent_terminal
):
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    connect_agent_terminal(admin, native_agent_terminal, person, name=name)
    page = page_for(person)
    choose_terminal(page, name)
    select_model(page, "codex/codex-fake")
    prompt = f"think harder {uuid.uuid4().hex[:6]}"

    page.get_by_label("Model controls", exact=True).click()
    expect(model_control_row(page, "Reasoning effort")).to_have_accessible_name(
        "Reasoning effort medium"
    )
    page.keyboard.press("Escape")
    choose_model_control(page, "Reasoning effort", "high")
    send(page, prompt)
    expect_reply(page, f"codex heard: {prompt} [model codex-fake,")

    turns = [
        message["params"]
        for message in native_agent_terminal.messages("codex")
        if message.get("method") == "turn/start" and prompt in str(message["params"])
    ]
    assert [turn.get("effort") for turn in turns] == ["high"], (
        f"the picked effort did not reach the agent's turn: {turns}"
    )


def test_a_folders_new_chat_offers_the_agents_of_its_terminal_and_directory(
    page_for, make_user, admin, preserve
):
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    with serving_terminal() as terminal:
        agents = serving_agents(terminal)
        agents.catalog = lambda folder: catalog(
            agent("opencode", {"id": f"model-of-{(folder or 'nowhere').rsplit('/', 1)[-1]}"})
        )
        connection = terminal.connection(name=name)
        connection["config"]["access_grants"] = [read_grant(person.id)]
        with admin.client() as client:
            configure_terminals(client, connection)
        folder_name = f"Atlas {uuid.uuid4().hex[:6]}"
        with person.client() as client:
            created = client.post(
                "/api/v1/folders/",
                json={
                    "name": folder_name,
                    "data": {"machine_id": connection["id"], "working_directory": "/srv/atlas"},
                },
            )
        assert created.status_code == 200, f"creating the folder failed: {created.text}"

        outside = page_for(person)
        choose_terminal(outside, name)
        expect(model_options(outside, "opencode/model-of-work")).to_be_visible()
        model_search(outside).fill("opencode/model-of-atlas")
        expect(model_options(outside, "opencode/model-of-atlas")).to_have_count(0)

        inside = page_for(person, path=f"/folders/{created.json()['id']}")
        show_the_folders_chat(inside, folder_name, "/srv/atlas")
        select_model(inside, "opencode/model-of-atlas")
        # red on dev 53d741157 (passes again on 22fbeabe5): the chat tab took the default model
        # (finding open-webui-folder-page-agent-model-dropped)
        folder_chat = start_on_folder_page(inside, "map the coast")
        expect_reply(folder_chat, "Scripted agent heard: map the coast")
        assert agents.starts[-1].options["cwd"] == "/srv/atlas", (
            f"the folder chat's agent did not start in the folder's directory: {agents.starts[-1]}"
        )


def test_a_folders_chat_answers_while_its_terminal_has_not_listed_its_agents(
    page_for, make_user, admin, preserve, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    asked, released = threading.Event(), threading.Event()

    def held_in_the_folder(folder):
        if folder == "/srv/atlas":
            asked.set()
            # bounded, so a page that waits for it cannot hang the run
            released.wait(timeout=90)
        return catalog(agent("opencode"))

    with serving_terminal() as terminal:
        agents = serving_agents(terminal)
        agents.catalog = held_in_the_folder
        # a chat on the folder's machine is offered the machine's own tools
        terminal.route("GET", "/openapi.json", json_answer(TOOL_SPEC))
        connection = terminal.connection(name=name)
        connection["config"]["access_grants"] = [read_grant(person.id)]
        with admin.client() as client:
            configure_terminals(client, connection)
        folder_name = f"Atlas {uuid.uuid4().hex[:6]}"
        with person.client() as client:
            created = client.post(
                "/api/v1/folders/",
                json={
                    "name": folder_name,
                    "data": {"machine_id": connection["id"], "working_directory": "/srv/atlas"},
                },
            )
        assert created.status_code == 200, f"creating the folder failed: {created.text}"
        try:
            page = page_for(person, path=f"/folders/{created.json()['id']}")
            folder = page.get_by_role("main").get_by_role("region", name="Folder")
            expect(folder.get_by_role("heading", name=folder_name, exact=True)).to_be_visible()
            expect(
                main_chat(page).input, "the folder's chat waits for its terminal to list agents"
            ).to_be_visible()
            assert asked.wait(timeout=15), "the folder page never asked its terminal for the agents"

            question = f"chart the reef {uuid.uuid4().hex[:6]}"
            upstream.queue(reply.text("The reef is charted.", match=reply.answering(question)))
            folder_chat = start_on_folder_page(page, question)
            expect_reply(folder_chat, "The reef is charted.")
        finally:
            released.set()


def test_an_agent_model_has_no_edit_entry_and_is_not_offered_as_a_base_model(
    page_for, make_user, admin, preserve, agent_terminal
):
    preserve(TERMINAL_SERVERS_CONFIG)
    owner = make_user(role="admin")
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    connect_agent_terminal(admin, agent_terminal, owner, name=name)
    page = page_for(owner)
    choose_terminal(page, name)

    def offers_edit(model_name: str) -> bool:
        """Whether the model's More Options in the model selector hold Edit."""
        row = model_options(page, model_name)
        row.hover()
        row.get_by_label("More Options", exact=True).click()
        menu = page.get_by_role("menu")
        expect(menu.get_by_role("menuitem", name="Copy Link", exact=True)).to_be_visible()
        offered = menu.get_by_role("menuitem", name="Edit", exact=True).count() == 1
        page.keyboard.press("Escape")
        expect(menu).to_have_count(0)
        # the first Escape may leave the selector open
        if model_search(page).count():
            page.keyboard.press("Escape")
        expect(model_search(page)).to_have_count(0)
        return offered

    assert offers_edit(MOCK_MODEL_ID), "the provider's model offers an admin no Edit"
    assert not offers_edit(AGENT_NAME), "an agent model offers Edit"

    page.get_by_role("link", name="Workspace", exact=True).click()
    page.get_by_role("button", name="Create", exact=True).click()
    page.wait_for_url(re.compile(r"/workspace/models/create"))
    page.get_by_role("main").get_by_role("button", name="Select a base model", exact=True).click()
    bases = page.get_by_role("listbox", name="Available models")
    model_search(page).fill(MOCK_MODEL_ID)
    expect(bases.get_by_role("option", name=f"Select {MOCK_MODEL_ID} model")).to_be_visible()
    model_search(page).fill("opencode")
    expect(bases.get_by_role("option")).to_have_count(0)


def test_a_pinned_pi_agent_model_opens_a_chat_on_that_model(
    page_for, make_user, admin, preserve, native_agent_terminal
):
    """Regression (open-webui#34168): a Pi or Cursor agent model kept a `/` or brackets in its id,
    encoded, so its pin opened a new chat on "Select a model". Fixed by PR #34171 (742909319)."""
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    name = f"Agent box {uuid.uuid4().hex[:6]}"
    connection = connect_agent_terminal(admin, native_agent_terminal, person, name=name)
    with person.client() as client:
        listed = client.get("/api/models", params={"machine_id": connection["id"]})
        assert listed.status_code == 200, listed.text
        # the id as Open WebUI gives it, which the pin stores
        pi = next(m["id"] for m in listed.json()["data"] if m["name"] == "pi/acme/pi-fake")
        pinned = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"pinnedModels": [pi]}}
        )
    assert pinned.status_code == 200, pinned.text
    page = page_for(person)
    choose_terminal(page, name)
    prompt = f"pinned hello {uuid.uuid4().hex[:6]}"

    sidebar = open_sidebar(page)
    chat = open_chat_tab_from(page, sidebar.get_by_role("link", name="pi/acme/pi-fake"))
    expect(chat.button("Selected model: pi/acme/pi-fake")).to_be_visible()
    chat.send(prompt)
    chat.expect_reply(f"pi heard: {prompt} [model acme/pi-fake,")


def _wait_for_chat_title(account, chat_id: str, expected: str, timeout: float = 20.0) -> str:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        with account.client() as client:
            fetched = client.get(f"/api/v1/chats/{chat_id}")
        assert fetched.status_code == 200, fetched.text
        last = fetched.json()["title"]
        if last == expected:
            return last
        time.sleep(0.2)
    raise AssertionError(f"expected chat {chat_id} title {expected!r}, still {last!r}")


@pytest.mark.regression
def test_coding_agent_chats_in_a_folder_or_chat_tab_get_shortened_and_generated_titles(
    page_for, make_user, admin, preserve, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    preserve("tasks")
    person = make_user()
    box_name = f"Agent box {uuid.uuid4().hex[:6]}"
    with serving_terminal() as terminal:
        agents = serving_agents(terminal)
        agents.catalog = lambda _folder: catalog(agent("opencode", {"id": "title-agent"}))
        connection = terminal.connection(name=box_name)
        connection["config"]["access_grants"] = [read_grant(person.id)]
        with admin.client() as client:
            configure_terminals(client, connection)
        folder_name = f"Harbour {uuid.uuid4().hex[:6]}"
        with person.client() as client:
            created = client.post(
                "/api/v1/folders/",
                json={
                    "name": folder_name,
                    "data": {"machine_id": connection["id"], "working_directory": "/srv/harbour"},
                },
            )
        assert created.status_code == 200, created.text
        folder_id = created.json()["id"]

        # With title generation off, a folder coding-agent chat shortens its >50-char first prompt
        long_prompt = (
            f"Inspect the harbour lighthouse timing relay circuit and record every reading "
            f"{uuid.uuid4().hex[:6]}"
        )
        assert len(long_prompt) > 60
        folder_page = page_for(person, path=f"/folders/{folder_id}")
        show_the_folders_chat(folder_page, folder_name, "/srv/harbour")
        select_model(folder_page, "opencode/title-agent")
        folder_chat = start_on_folder_page(folder_page, long_prompt)
        expect_reply(folder_chat, f"Scripted agent heard: {long_prompt}")
        expect(folder_chat.stop_button).to_have_count(0, timeout=REPLY_TIMEOUT_MS)

        expected_short = long_prompt[:50]
        _wait_for_chat_title(person, folder_chat.chat_id, expected_short)
        expect(folder_chat.tab).to_have_text(expected_short, timeout=REPLY_TIMEOUT_MS)

        # With title generation on, a chat tab with a coding agent gets the generated title
        with admin.client() as client:
            current_tasks = client.get("/api/v1/system_model/config").json()
            updated = client.post(
                "/api/v1/system_model/config/update",
                json={
                    **current_tasks,
                    "SYSTEM_MODEL": "",
                    "SYSTEM_MODEL_EXTERNAL": MOCK_MODEL_ID,
                    "ENABLE_TITLE_GENERATION": True,
                },
            )
            assert updated.status_code == 200, updated.text

        generated_title = f"Lighthouse Relay Check {uuid.uuid4().hex[:6]}"
        tab_prompt = (
            f"Review the north breakwater power telemetry log and summarize every anomaly "
            f"{uuid.uuid4().hex[:6]}"
        )
        upstream.queue(
            reply.text(
                json.dumps({"title": generated_title}),
                match=reply.answering("Generate a concise"),
            )
        )
        folder_chat.tab_bar.get_by_role("button", name="New tab", exact=True).click()
        folder_page.get_by_role("menu").get_by_role(
            "menuitem", name=re.compile(r"^New Chat\b")
        ).click()
        new_tab_panel = folder_page.get_by_role("tabpanel", name=re.compile(r"^New Chat \d+$"))
        expect(new_tab_panel).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
        panel_id = new_tab_panel.get_attribute("id")
        assert panel_id, "new chat tab panel has no id"

        tab_chat = ChatSurface(folder_page, folder_page.locator(f"[id='{panel_id}']"), "side chat")
        expect(tab_chat.input).to_be_visible(timeout=REPLY_TIMEOUT_MS)
        select_model(tab_chat, "opencode/title-agent")
        tab_chat.send(tab_prompt)
        tab_chat.expect_reply(f"Scripted agent heard: {tab_prompt}")
        expect(tab_chat.stop_button).to_have_count(0, timeout=REPLY_TIMEOUT_MS)

        expect(tab_chat.tab).to_have_text(generated_title, timeout=REPLY_TIMEOUT_MS)
        with person.client() as client:
            all_res = client.get("/api/v1/chats/all")
        assert all_res.status_code == 200, all_res.text
        chats = [json.loads(line) for line in all_res.text.splitlines() if line.strip()]
        assert any(chat["title"] == generated_title for chat in chats), (
            f"generated title {generated_title!r} not stored in chat list: "
            f"{[chat['title'] for chat in chats]}"
        )
