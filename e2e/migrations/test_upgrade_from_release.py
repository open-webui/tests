"""Journey: data written by earlier releases, as its people find it in the app after the upgrade.

The browser twin of integration/migrations/test_upgrade_from_release.py, on two of its data sets
(`harness.upgraded_release`), the v0.10.2 SQLite one and the newest Postgres one; the twin runs
all six. The checkout boots on what each release wrote, with the environment the release ran
with, and each account signs in with its old password. Alice's chat opens on the
branch she was last on, with her file, the tool call and the other branch one click away, and the
reply the old server answered from the handbook opens the passage it cited. Her pinned chat, her
nested folders and her archived chat are where she left them, and she can continue an old chat,
whose earlier turns reach the model and whose new turn is still there after a reload. Bob opens
the note Alice shared, starts new chats on the default model he picked and asks the knowledge
base. Group and default permissions decide the workspace and the chat menu as before, prompts
insert their text by their command, the shared tool runs, the admin's filter is still on and the
channel keeps its message, reaction and thread. Alice's old skill opens in the editor with its
instructions and saves a new version on top of the one the skill history migration gave it,
and Bob, who reads it through the group, mentions it in a new chat and the model gets it.
A second tool and filter were saved with plain def methods, which since dev 2a01914ff (#35240)
must be async def. The filter shows switched off, opening its valves names the method to fix
and its editor names it too when a save is refused; the tool answers Alice's chat with the method
to fix, shows switched off and opening its valves names the method. Once the admin makes each
async in its editor and switches it on, the filter's valves open again and the tool answers Alice.

The chats v0.13.4 saved, after the move of chat messages into rows (`5e7a2c9d4b13`, PR
open-webui/open-webui#34689), run on both v0.13.4 sets: each shows every question and answer of
its branch, the reply with a tool call keeps its steps with the tool's output and its reasoning
folded, the edited reply shows the edited text, the regenerated reply counts 2/2 without the
deleted version, two models' answers stand side by side, the delegated task opens on the
sub-agent's report, whose own chat opens too, the cited reply keeps its source and the chat
started in a folder is listed in it.

Automations v0.13.5 saved in their flat shape, before `68fed817af47` moved them to triggers and
an action, run on the v0.13.5 automations set: the list names each one's schedule and webhook (or
None), and the digest's page shows its Daily schedule, its old webhook URL, its folder and its
two runs. The integration twin, integration/migrations/test_automations_upgrade.py, checks every
field and that the old URLs still start runs.

Discriminates: passes on dev ebc6add67 for both data sets; with the last migration of a copy of it
mangling one kind of data on the v0.10.2 SQLite set, each test fails on its kind: assistant replies
blanked (the branch, cited reply and continuation tests), the regenerated branch dropped (the
branch test), stored sources dropped (the citation test), pins, folder nesting, the chat's folder
or the archive flag cleared, the note emptied, user settings reset, group and default permissions
reset, prompt commands renamed, the knowledge base's grants dropped, the tool's source broken, the
filter switched off and the channel's reactions and thread links dropped. With the skill history
migration (`d6a8c3f912ab`) of a copy setting no `version_id`, the editor test fails on both sets
(the save is refused as a conflict); with it writing `SKILL.md` empty, the editor opens the skill
without its instructions.
The v0.13.4 chat tests pass on dev 893584700 on both v0.13.4 sets, and all but the folder test
(whose sidebar opens another way there) pass on v0.13.4 itself with its own frontend; with
`5e7a2c9d4b13` of a backend copy clearing each moved reply's output items, the tool reply and
delegation tests fail on the SQLite set (no steps to open).
The automation test passes on dev affe67b7d; with `68fed817af47` of a backend copy skipping the
webhook it fails (the list and the page show no webhook).
The two plain def tests pass on dev affe67b7d on both data sets and fail in a backend copy of it
whose async check lets every method through (the filter stays on, the tool answers).
That the valves of each name the method passes with the frontend of faab9f2b2 (branch
fix/valves-load-reason of Classic298/open-webui) and fails with dev eba8cf55a's, whose toast only
says "Failed to load valves".
"""

from __future__ import annotations

import re
from typing import Iterator

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.file_context import file_context_ticked
from harness.instance import resolve_backend, resolve_frontend_build
from harness.upgraded_release import Upgraded, data_set_params, upgraded_release
from harness.upstream import MOCK_MODEL_ID
from utils.automations_page import automation_page, automation_row, expect_schedule, webhook_url
from utils.cached_chat import attach_from_menu, calling, turn_on_tool
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, replies, send
from utils.citations_files import expect_marked, file_panel
from utils.notes_page import note_rows
from utils.sidebar_chats import chat_menu, chat_row
from utils.sidebar_folders import folder_row
from utils.user_menu import open_settings
from utils.user_settings import PREFERENCES_TAB
from utils.workspace_list import item_rows

pytestmark = [
    pytest.mark.journey,
    pytest.mark.slow,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
]

RELEASE_ENVIRONMENT = {
    # the releases ran with it, so every account could chat with the provider's model
    "BYPASS_MODEL_ACCESS_CONTROL": "true",
    "CORS_ALLOW_ORIGIN": "*",
}


KEPT_DATA_SETS = {"v0.10.2-sqlite", "v0.11.4-postgres"}
# chats as 0.13 stores them, kept whole per message: the move into rows changes what each holds
V013_DATA_SETS = [param for param in data_set_params() if param.id.startswith("v0.13.")]
# automations in the flat shape, before triggers; the integration twin runs the Postgres set too
AUTOMATION_DATA_SETS = [
    param for param in data_set_params(having="automations") if param.id.endswith("-sqlite")
]


@pytest.fixture(
    scope="module", params=[param for param in data_set_params() if param.id in KEPT_DATA_SETS]
)
def upgraded(request, tmp_path_factory) -> Iterator[Upgraded]:
    backend = resolve_backend()
    build = resolve_frontend_build(backend) if backend else None
    if build is None:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    name = request.param
    settings = {**RELEASE_ENVIRONMENT, "FRONTEND_BUILD_DIR": str(build)}
    with upgraded_release(name, tmp_path_factory.mktemp(name), settings) as release:
        yield release


@pytest.fixture
def provider(upgraded):
    upgraded.provider.reset()
    return upgraded.provider


@pytest.fixture
def open_as(page_for, upgraded):
    """`open_as(who, path)` opens `path` signed in as a manifest account."""

    def open_page(who: str, path: str = "/") -> Page:
        page = page_for(upgraded.actor(who))
        if path != "/":
            page.goto(path)
        return page

    return open_page


def _sidebar(page: Page) -> Locator:
    # with unread notifications the name reads "Open Sidebar · Notifications (1)"
    page.get_by_role("button", name=re.compile(r"^Open Sidebar( ·|$)")).click()
    return page.get_by_role("navigation", name="Chat history")


def _expand(sidebar: Locator, section: str) -> None:
    toggle = sidebar.get_by_role("button", name=section, exact=True)
    expect(toggle).to_be_visible()
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()


def _open_folder(sidebar: Locator, name: str) -> None:
    folder_row(sidebar, name).get_by_role("button").first.click()


def _folder_with_its_chats(sidebar: Locator, folder_id: str) -> Locator:
    """The folder's row and what is listed under it, which share no accessible name."""
    row = sidebar.locator(f"#folder-{folder_id}-button")
    return row.locator("xpath=ancestor::div[@draggable][1]")


def _open_settings_tab(page: Page, tab: str) -> Locator:
    open_settings(page)
    settings = page.get_by_role("dialog")
    settings.get_by_role("tab", name=tab).click()
    return settings


def _workspace_tabs(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("navigation")


def _command_suggestions(page: Page, typed: str) -> Locator:
    expect(chat_input(page)).to_be_visible()
    chat_input(page).click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.press("Backspace")
    page.keyboard.type(f"/{typed}")
    return page.get_by_role("tooltip")


def _the_chat_asking(question: str):
    """A `match` for the streamed chat request, which the title and query tasks are not."""
    asking = reply.answering(question)
    return lambda body: bool(body.get("stream")) and asking(body)


def _after_a_tool_result(body: dict) -> bool:
    return reply.conversation(body)[-1]["role"] == "tool"


def _turn_with(page: Page, text: str) -> Locator:
    """The whole turn holding `text`, its branch arrows and result buttons included."""
    return conversation(page).get_by_role("listitem").filter(has_text=text)


def test_the_old_chat_opens_on_its_branch_with_the_file_and_the_tool_call(open_as, upgraded):
    branched = upgraded.manifest["chats"]["branched"]
    page = open_as("alice", f"/c/{branched['id']}")
    chat = conversation(page)

    expect(last_reply(page)).to_contain_text("A light jacket.")
    expect(chat.get_by_text("What should I pack for Vienna?")).to_be_visible()
    expect(chat.get_by_role("button", name=re.compile("packing.txt"))).to_be_visible()
    regenerated = _turn_with(page, "It is sunny, so pack sunglasses.")
    expect(regenerated.get_by_text("2/2")).to_be_visible()
    regenerated.get_by_role("button", name="View Result from get_weather").click()
    expect(regenerated.get_by_text("Sunny in Vienna").first).to_be_visible()

    regenerated.get_by_role("button", name="Previous message").click()

    expect(last_reply(page)).to_contain_text("Pack an umbrella.")
    expect(_turn_with(page, "Pack an umbrella.").get_by_text("1/2")).to_be_visible()
    expect(chat.get_by_text("And for the evening?")).to_have_count(0)


def test_the_cited_reply_opens_the_passage_it_was_answered_from(open_as, upgraded):
    cited, knowledge = upgraded.manifest["chats"]["cited"], upgraded.manifest["knowledge"]
    page = open_as("alice", f"/c/{cited['id']}")

    expect(last_reply(page)).to_contain_text("Behind the blue door")
    expect(conversation(page).get_by_role("button", name="Toggle 1 source")).to_be_visible()
    marker = f"View source: {knowledge['filename']}"
    last_reply(page).get_by_role("button", name=marker).click()

    # since 072d0b51d the cited file opens beside the chat with the cited text marked
    cited = file_panel(page, knowledge["filename"]).get_by_text(knowledge["text"], exact=True)
    expect_marked(cited)


def _shown_path(chat: dict) -> list[dict]:
    """The messages a chat shows on its current branch, first to last, as the manifest has them."""
    messages, path, current = chat["messages"], [], chat["current_id"]
    while current:
        path.insert(0, messages[current])
        current = messages[current]["parent"]
    return path


def _shown_answers(chat: dict, question: dict) -> list[dict]:
    """The answers to `question` on screen: the one on the branch and other models' beside it."""
    stored, path = chat["stored"], _shown_path(chat)
    [on_branch] = [child for child in question["children"] if chat["messages"][child] in path]
    beside = [
        child
        for child in question["children"]
        if stored[child]["model"] != stored[on_branch]["model"]
    ]
    return [chat["messages"][child] for child in [on_branch, *beside]]


def _open_chat(open_as, chat: dict) -> Page:
    page = open_as("alice", f"/c/{chat['id']}")
    expect(conversation(page).get_by_text(_shown_path(chat)[0]["content"])).to_be_visible()
    return page


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_every_message_of_a_chat_v0_13_saved_shows_its_text(open_as, upgraded):
    chats = [chat for chat in upgraded.manifest["chats"].values() if "stored" in chat]
    assert len(chats) >= 6, f"the data set holds too few chats v0.13 saved: {chats}"
    page = open_as("alice")
    for chat in chats:
        page.goto(f"/c/{chat['id']}")
        path = _shown_path(chat)
        questions = [entry for entry in path if entry["role"] == "user"]
        answers = [answer for question in questions for answer in _shown_answers(chat, question)]
        shown_questions = conversation(page).locator(".chat-user")
        expect(shown_questions.first).to_contain_text(questions[0]["content"])
        expect(shown_questions).to_have_count(len(questions))
        for index, question in enumerate(questions):
            expect(shown_questions.nth(index)).to_contain_text(question["content"])
        expect(replies(page)).to_have_count(len(answers))
        for index, answer in enumerate(answers):
            expect(replies(page).nth(index), f"{chat['title']}: reply {index}").to_contain_text(
                answer["content"]
            )
        # what the model's skill list returned stayed out of sight in v0.13.4
        expect(conversation(page).get_by_text("Plans multi-city trips by train.")).to_have_count(0)


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_the_tool_reply_keeps_its_steps_with_the_tool_output_and_folded_reasoning(
    open_as, upgraded
):
    tooled = upgraded.manifest["chats"]["tooled"]
    page = _open_chat(open_as, tooled)
    reply_turn = last_reply(page)
    expect(reply_turn).to_contain_text(tooled["answer"])
    thoughts = reply_turn.get_by_text(tooled["reasoning"])
    expect(thoughts).to_be_hidden()

    reply_turn.get_by_role("button", name="Toggle details", expanded=False).click()
    reply_turn.get_by_role("button", name="View Result from get_weather").click()

    expect(reply_turn.get_by_text("Sunny in Graz").first).to_be_visible()
    expect(thoughts).to_be_hidden()
    reply_turn.get_by_text("Thought for").click()
    expect(thoughts).to_be_visible()


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_the_reply_edited_in_v0_13_shows_the_edited_text(open_as, upgraded):
    edited = upgraded.manifest["chats"]["edited"]
    page = _open_chat(open_as, edited)

    expect(last_reply(page).get_by_text(edited["edited_text"], exact=True)).to_be_visible()
    expect(last_reply(page).get_by_text("Burg Kreuzenstein.", exact=True)).to_have_count(0)


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_a_regenerated_reply_counts_its_kept_versions_without_the_deleted_one(open_as, upgraded):
    regenerated = upgraded.manifest["chats"]["regenerated"]
    first, last = regenerated["texts"]
    page = _open_chat(open_as, regenerated)
    expect(last_reply(page)).to_contain_text(last)
    expect(_turn_with(page, last).get_by_text("2/2")).to_be_visible()

    _turn_with(page, last).get_by_role("button", name="Previous message").click()

    expect(last_reply(page)).to_contain_text(first)
    expect(_turn_with(page, first).get_by_text("1/2")).to_be_visible()
    _turn_with(page, first).get_by_role("button", name="Next message").click()
    expect(last_reply(page)).to_contain_text(last)
    expect(conversation(page).get_by_text("Melk Abbey by train.")).to_have_count(0)


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_two_models_answers_still_stand_side_by_side(open_as, upgraded):
    side_by_side, model = upgraded.manifest["chats"]["side_by_side"], upgraded.manifest["model"]
    page = _open_chat(open_as, side_by_side)

    expect(replies(page)).to_have_count(2)
    expect(replies(page).filter(has_text="The Albertina.")).to_be_visible()
    expect(replies(page).filter(has_text="The handbook says the Leopold.")).to_be_visible()
    for name in (MOCK_MODEL_ID, model["name"]):
        expect(conversation(page).get_by_text(name, exact=True)).to_be_visible()


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_the_delegated_task_opens_on_the_sub_agents_report(open_as, upgraded):
    delegating, subagent = (
        upgraded.manifest["chats"]["delegating"],
        upgraded.manifest["chats"]["subagent"],
    )
    page = _open_chat(open_as, delegating)
    reply_turn = last_reply(page)
    report = reply_turn.get_by_text(subagent["answer"])
    expect(reply_turn).to_contain_text(delegating["messages"][delegating["reply_id"]]["content"])
    expect(report).to_be_hidden()

    reply_turn.get_by_role("button", name=re.compile(re.escape(delegating["task"]))).click()

    expect(report.first).to_be_visible()
    own_chat = _open_chat(open_as, subagent)
    expect(last_reply(own_chat)).to_contain_text(subagent["answer"])


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_the_chat_started_in_a_folder_is_listed_in_it(open_as, upgraded):
    foldered, folders = upgraded.manifest["chats"]["foldered"], upgraded.manifest["folders"]
    [folder] = [entry for entry in folders.values() if entry["id"] == foldered["folder_id"]]
    sidebar = _sidebar(open_as("alice"))
    _expand(sidebar, "Folders")

    _open_folder(sidebar, folder["name"])

    expect(
        chat_row(_folder_with_its_chats(sidebar, folder["id"]), foldered["title"])
    ).to_be_visible()


@pytest.mark.parametrize("upgraded", V013_DATA_SETS, indirect=True)
def test_the_cited_reply_of_v0_13_keeps_its_source(open_as, upgraded):
    cited, knowledge = upgraded.manifest["chats"]["cited"], upgraded.manifest["knowledge"]
    page = open_as("alice", f"/c/{cited['id']}")

    expect(last_reply(page)).to_contain_text("Behind the blue door")
    expect(last_reply(page).get_by_role("button", name="Toggle 1 source")).to_be_visible()
    marker = last_reply(page).get_by_role("button", name=f"View source: {knowledge['filename']}")
    expect(marker).to_be_visible()


def test_the_pinned_chat_sits_in_its_nested_folder_once_unpinned(open_as, upgraded):
    folders, branched = upgraded.manifest["folders"], upgraded.manifest["chats"]["branched"]
    sidebar = _sidebar(open_as("alice"))
    expect(sidebar.get_by_role("button", name="Pinned", exact=True)).to_be_visible()
    expect(chat_row(sidebar, branched["title"])).to_be_visible()
    _expand(sidebar, "Folders")
    child_folder = folder_row(sidebar, folders["child"]["name"])
    expect(folder_row(sidebar, folders["parent"]["name"])).to_be_visible()
    expect(child_folder).to_have_count(0)
    _open_folder(sidebar, folders["parent"]["name"])
    expect(child_folder).to_be_visible()

    chat_menu(sidebar, branched["title"]).get_by_role("menuitem", name="Unpin").click()

    expect(sidebar.get_by_role("button", name="Pinned", exact=True)).to_have_count(0)
    _open_folder(sidebar, folders["child"]["name"])
    in_child_folder = _folder_with_its_chats(sidebar, folders["child"]["id"])
    expect(chat_row(in_child_folder, branched["title"])).to_be_visible()


def test_the_archived_chat_is_in_the_archive_and_not_the_sidebar(open_as, upgraded):
    archived = upgraded.manifest["chats"]["archived"]
    page = open_as("alice")
    sidebar = _sidebar(page)
    live_title = upgraded.manifest["chats"]["live"]["title"]
    expect(chat_row(sidebar, live_title)).to_be_visible()
    expect(chat_row(sidebar, archived["title"])).to_have_count(0)

    settings = _open_settings_tab(page, "Archived Chats")

    expect(settings.get_by_text(archived["title"])).to_be_visible()


def test_an_old_chat_continues_and_keeps_the_new_turn(open_as, upgraded, provider):
    live = upgraded.manifest["chats"]["live"]
    page = open_as("alice", f"/c/{live['id']}")
    expect(last_reply(page)).to_contain_text("Try it with lemon.")
    question = "Is it from Vienna?"
    provider.queue(reply.text("Yes, the Wiener Schnitzel is.", match=_the_chat_asking(question)))

    send(page, question)

    expect_reply(page, "Yes, the Wiener Schnitzel is.")
    [request] = [body for body in provider.chat_requests() if _the_chat_asking(question)(body)]
    sent = [(entry["role"], entry["content"]) for entry in reply.conversation(request)]
    assert sent[-5:] == [
        ("user", "What is a Schnitzel?"),
        ("assistant", "Schnitzel is a breaded cutlet."),
        ("user", "How do I eat it?"),
        ("assistant", "Try it with lemon."),
        ("user", question),
    ], sent
    page.reload()
    expect(last_reply(page)).to_contain_text("Yes, the Wiener Schnitzel is.")
    expect(replies(page)).to_have_count(3)
    expect(conversation(page).get_by_text("How do I eat it?")).to_be_visible()


def test_the_shared_note_opens_with_its_text_for_the_account_it_was_shared_with(open_as, upgraded):
    note = upgraded.manifest["note"]
    page = open_as("bob", "/notes")
    listed = note_rows(page)

    listed.filter(has_text=note["title"]).click()

    expect(page.get_by_role("main").get_by_text("dark chocolate")).to_be_visible()
    expect(page.get_by_role("main").get_by_text("apples")).to_be_visible()


def test_new_chats_open_on_the_default_model_picked_before_the_upgrade(open_as, upgraded):
    model = upgraded.manifest["model"]
    page = open_as("bob")

    selected = page.get_by_role("button", name=f"Selected model: {model['name']}")

    expect(selected).to_be_visible()


def test_an_interface_setting_saved_before_the_upgrade_is_still_off(open_as):
    settings = _open_settings_tab(open_as("alice"), PREFERENCES_TAB)

    switch = settings.get_by_role("switch", name="Chat Bubble UI")

    expect(switch).to_have_attribute("aria-checked", "false")


def test_group_and_default_permissions_shape_the_workspace_and_chat_menu(open_as, upgraded):
    member = open_as("alice", "/workspace/prompts")
    expect(_workspace_tabs(member).get_by_role("link", name=re.compile("^Prompts"))).to_be_visible()
    expect(_workspace_tabs(member).get_by_role("link", name=re.compile("^Models"))).to_be_visible()
    outsider = open_as("carol", "/workspace/prompts")
    expect(
        _workspace_tabs(outsider).get_by_role("link", name=re.compile("^Prompts"))
    ).to_be_visible()
    expect(_workspace_tabs(outsider).get_by_role("link", name=re.compile("^Models"))).to_have_count(
        0
    )

    live_title = upgraded.manifest["chats"]["live"]["title"]
    menu = chat_menu(_sidebar(member), live_title)

    expect(menu.get_by_role("menuitem", name="Archive")).to_be_visible()
    expect(menu.get_by_role("menuitem", name="Delete")).to_have_count(0)


def test_prompts_insert_their_text_by_their_command_for_their_readers(open_as, upgraded):
    prompts = upgraded.manifest["prompts"]
    page = open_as("alice")
    suggestions = _command_suggestions(page, "")
    for command, prompt in prompts.items():
        expect(
            suggestions.get_by_role("button", name=f"{command} {prompt['name']}", exact=True)
        ).to_be_visible()

    _command_suggestions(page, "summ").get_by_role("button", name=re.compile("^summarize")).click()

    expect(chat_input(page)).to_have_text(prompts["summarize"]["content"])
    _command_suggestions(page, "alice").get_by_role(
        "button", name=re.compile("^alice-draft")
    ).click()
    expect(chat_input(page)).to_have_text(prompts["alice-draft"]["content"])

    outsider = _command_suggestions(open_as("carol"), "")
    expect(outsider.get_by_role("button", name=re.compile("^Settings"))).to_be_visible()
    expect(outsider.get_by_role("button", name=re.compile("^summarize"))).to_have_count(0)


def test_the_knowledge_base_answers_a_new_chat_from_its_old_file(open_as, upgraded, provider):
    knowledge = upgraded.manifest["knowledge"]
    question = "Which door hides the key?"
    provider.queue(reply.text("The blue one.", match=_the_chat_asking(question)))

    # the base's text reaches the prompt only with File Context ticked
    with file_context_ticked(upgraded.actor("admin")):
        page = open_as("bob")
        attach_from_menu(page, "Knowledge", knowledge["name"])
        send(page, question)
        expect_reply(page, "The blue one.")
    [request] = [body for body in provider.chat_requests() if _the_chat_asking(question)(body)]
    sent = "\n".join(str(entry["content"]) for entry in request["messages"])
    assert knowledge["text"] in sent, "the old file's text did not reach the model"


def test_the_shared_tool_runs_in_a_new_chat(open_as, upgraded, provider):
    tool = upgraded.manifest["tool"]
    page = open_as("alice")
    _turn_on_the_tool(page, tool)
    question = "What is the weather in Graz?"
    provider.queue(
        calling("get_weather", {"city": "Graz"}, match=_the_chat_asking(question)),
        reply.text("Pack sunglasses for Graz.", match=_after_a_tool_result),
    )

    send(page, question)

    expect_reply(page, "Pack sunglasses for Graz.")
    [answered] = [body for body in provider.chat_requests() if _after_a_tool_result(body)]
    results = [
        entry["content"] for entry in reply.conversation(answered) if entry["role"] == "tool"
    ]
    assert any("Sunny in Graz" in str(result) for result in results), results


def test_the_filter_function_is_still_on(open_as, upgraded):
    function = upgraded.manifest["function"]
    page = open_as("admin", "/admin/functions")

    row = _named_row(page, function["name"])

    expect(row.get_by_role("switch")).to_be_checked()


def _made_async(upgraded: Upgraded, kind: str, plugin: dict) -> str:
    """The plugin's stored source with its plain def method written as async def."""
    stored = upgraded.get("admin", f"/api/v1/{kind}/id/{plugin['id']}")
    assert stored.status_code == 200, stored.text
    plain = f"    def {plugin['method']}("
    assert plain in stored.json()["content"], f"the stored {kind} has no plain def method"
    return stored.json()["content"].replace(plain, f"    async def {plugin['method']}(")


def _named_row(page: Page, name: str) -> Locator:
    """The row titled exactly `name`; the seeded plain def plugins' names hold the others'."""
    return item_rows(page).filter(has=page.get_by_text(name, exact=True))


def _replace_code(page: Page, source: str) -> None:
    page.get_by_role("main").locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(source)


def _switch_on(page: Page, switch: Locator) -> None:
    # the switch flips before the server has stored it
    with page.expect_response(lambda response: response.url.endswith("/toggle")) as toggled:
        switch.click()
    assert toggled.value.ok, toggled.value.text()
    expect(switch).to_be_checked()


def _expect_valves_to_name(page: Page, row: Locator, method: str) -> None:
    row.get_by_role("button", name="Valves").click()
    expect(page.get_by_text(re.compile(rf"async def\W+{method}$"))).to_be_visible()


def _save_edit(page: Page) -> None:
    page.get_by_role("main").get_by_role("button", name="Save", exact=True).click()


def test_the_plain_def_filter_is_switched_off_says_why_and_comes_back_once_made_async(
    open_as, upgraded
):
    function = upgraded.manifest["plain_function"]
    page = open_as("admin", "/admin/functions")
    row = _named_row(page, function["name"])
    expect(row.get_by_role("switch")).not_to_be_checked()
    _expect_valves_to_name(page, row, function["method"])

    page.goto(f"/admin/functions/edit?id={function['id']}")
    editor = page.get_by_role("main")
    expect(editor.locator(".cm-content")).to_contain_text("class Filter")
    editor.get_by_role("textbox", name="Function Description").fill("Adds emphasis loudly")
    _save_edit(page)
    expect(page.get_by_text(re.compile(rf"async def\W+{function['method']}$"))).to_be_visible()

    _replace_code(page, _made_async(upgraded, "functions", function))
    _save_edit(page)
    expect(page.get_by_text("Function updated successfully")).to_be_visible()

    page.goto("/admin/functions")
    row = _named_row(page, function["name"])
    _switch_on(page, row.get_by_role("switch"))
    row.get_by_role("button", name="Valves").click()
    dialog = page.get_by_role("dialog").filter(has_text="Valves")
    expect(dialog.get_by_role("textbox")).to_have_value(function["valves"]["suffix"])


def _turn_on_the_tool(page: Page, tool: dict) -> None:
    turn_on_tool(page, re.compile(rf"^{re.escape(tool['name'])}$"))


def test_the_plain_def_tool_says_why_it_fails_is_switched_off_and_runs_again_once_made_async(
    open_as, upgraded, provider
):
    tool = upgraded.manifest["plain_tool"]
    page = open_as("alice")
    _turn_on_the_tool(page, tool)
    send(page, "What is the weather in Oslo?")
    expect_reply(page, f"Methods must be defined with async def: {tool['method']}")

    page = open_as("admin", "/workspace/tools")
    row = _named_row(page, tool["name"])
    expect(row.get_by_role("switch")).not_to_be_checked()
    _expect_valves_to_name(page, row, tool["method"])
    page.goto(f"/workspace/tools/edit?id={tool['id']}")
    expect(page.get_by_role("main").locator(".cm-content")).to_contain_text("class Tools")
    _replace_code(page, _made_async(upgraded, "tools", tool))
    _save_edit(page)
    expect(page.get_by_text("Tool updated successfully")).to_be_visible()
    page.goto("/workspace/tools")
    _switch_on(page, _named_row(page, tool["name"]).get_by_role("switch"))

    page = open_as("alice")
    _turn_on_the_tool(page, tool)
    question = "What is the weather in Graz?"
    provider.queue(
        calling(tool["method"], {"city": "Graz"}, match=_the_chat_asking(question)),
        reply.text("Pack sunglasses for Graz.", match=_after_a_tool_result),
    )
    send(page, question)

    expect_reply(page, "Pack sunglasses for Graz.")
    [answered] = [body for body in provider.chat_requests() if _after_a_tool_result(body)]
    results = [
        entry["content"] for entry in reply.conversation(answered) if entry["role"] == "tool"
    ]
    assert any("Sunny in Graz" in str(result) for result in results), results


def test_the_channel_keeps_its_message_reaction_and_thread(open_as, upgraded):
    channel = upgraded.manifest["channel"]
    page = open_as("alice")
    sidebar = _sidebar(page)
    _expand(sidebar, "Channels")
    sidebar.get_by_role("link", name=channel["name"]).click()
    main = page.get_by_role("main")

    expect(main.get_by_text(channel["message"]["content"])).to_be_visible()
    expect(main.get_by_role("button", name=f"{channel['reaction']} 1")).to_be_visible()
    main.get_by_role("button", name=re.compile("^1 Replies")).click()

    expect(page.get_by_text(channel["reply"]["content"])).to_be_visible()


def test_an_old_skill_opens_in_the_editor_and_saves_a_new_version(open_as, upgraded):
    skill = upgraded.manifest["skills"]["trip-planner"]
    page = open_as("alice", "/workspace/skills/edit?id=trip-planner")
    editor = page.get_by_role("main")
    expect(editor.get_by_placeholder("Skill Name")).to_have_value(skill["name"])
    expect(editor.get_by_text("Prefer night trains over flights.")).to_be_visible()

    editor.get_by_placeholder("Skill Description").fill("Plans trips by train and ferry.")
    editor.get_by_role("textbox", name="Commit message").fill("Mention ferries")
    editor.get_by_role("button", name="Save", exact=True).click()

    expect(page.get_by_text("Skill updated successfully")).to_be_visible()
    saved = upgraded.get("alice", "/api/v1/skills/id/trip-planner").json()
    assert (saved["description"], saved["content"]) == (
        "Plans trips by train and ferry.",
        skill["content"],
    )
    history = upgraded.get("alice", "/api/v1/skills/id/trip-planner/history").json()
    assert [entry["commit_message"] for entry in history] == ["Mention ferries", None]


def test_a_group_reader_mentions_an_old_skill_in_a_new_chat(open_as, upgraded, provider):
    skill = upgraded.manifest["skills"]["trip-planner"]
    page = open_as("bob")
    expect(chat_input(page)).to_be_visible()
    chat_input(page).click()
    page.keyboard.type("$Trip")
    page.get_by_role("button").filter(has_text=skill["name"]).click()
    question = "Which trains for Ljubljana?"
    provider.queue(reply.text("The night train.", match=_the_chat_asking(question)))

    page.keyboard.type(question)
    page.keyboard.press("Enter")

    expect_reply(page, "The night train.")
    [request] = [body for body in provider.chat_requests() if _the_chat_asking(question)(body)]
    given = "\n".join(reply.context_results(request, "view_skill"))
    assert "Prefer night trains over flights." in given, given


@pytest.mark.parametrize("upgraded", AUTOMATION_DATA_SETS, indirect=True)
def test_automations_from_v0_13_5_show_their_schedule_webhook_and_runs(open_as, upgraded):
    seeded = upgraded.manifest["automations"]
    digest = seeded["digest"]
    page = open_as("alice", "/automations")

    expect(automation_row(page, digest["name"])).to_contain_text(
        re.compile(r"Daily at 9:00\s*AM \+ Webhook")
    )
    expect(automation_row(page, seeded["hook"]["name"])).to_contain_text(re.compile(r"\bWebhook ·"))
    expect(automation_row(page, seeded["manual"]["name"])).to_contain_text("None ·")

    page.goto(f"/automations/{digest['id']}")
    token = digest["data"]["webhook"]["token"]
    old_url = page.evaluate("location.origin") + f"/api/v1/automations/hooks/{digest['id']}/{token}"
    expect_schedule(page, "day", at="09:00")
    expect(webhook_url(page)).to_have_text(old_url)
    expect(automation_page(page).get_by_text("Reports", exact=True)).to_be_visible()
    automation_page(page).get_by_role("tab", name="Run history").click()
    ran = automation_page(page).get_by_role("button", name=re.compile(r"^Succeeded\s+Ran\b"))
    expect(ran).to_have_count(len(digest["runs"]))
