"""Journey: what an admin saves in Admin Settings > Features changes what every user gets.

The Features switches there decide whether Notes, Canvas and Artifacts (the Library entry and its
sections) and Calendar are in a user's menu, whether the sidebar has Channels and Folders and
whether Settings has the Personalization tab of Memories; the two tests switch all seven on and all
seven off at once and walk them on one page. Default Interface
Settings, in Admin Settings > Interface, sets the interface every account starts from, while an
account's own choice still wins. Memory System Context switched off keeps a person's saved memories
out of what the model is sent. A Response Watermark is appended to every reply a user copies. The
Model Response Mode picked for channels decides whether a model mentioned there answers in a thread
or in the channel itself. A Folder Max File Count refuses, in a folder's edit dialog, a folder given
more files than it allows, with the limit named, while a folder within it saves its files. A Chat
Read Limit (0.13.1, #33695) typed there is saved and shown again after a reload, and clearing it
saves no limit. Tool Sandbox (0.14.0) toggles on with its Sandbox Engine dropdown and off again,
and persists across reloads on both the UI and the server. Memory character limits (User Memory
Limit, Context Memory Limit) and Background Memory Review with its Memory Review Interval (#36940)
are configured under Features next to Memories, hide when their parent switches are off, persist
across reloads and cap the user memories sent to the model.

Discriminates: passes on dev 30f3f6a8f; in a frontend build whose General form sends the stored
settings back in place of the edited ones, every test but the "own setting" one fails; in a backend
copy whose settings read lets the defaults win over the account's own, the "own setting" test
fails; in a frontend build of dev ebc6add67 whose folder dialog skips its file count check, the
folder refusal test fails. The folder tests were retargeted for 8d0ff76f2, whose folder
dialog uploads files from its Knowledge picker: they pass on dev 76ad6f97c (3 of 3), and the
refusal test fails in a build of it whose folder dialog skips the file count check. The Chat
Read Limit test passes on dev e8c0ad85e and fails in a backend copy that never saves the limit.
The Tool Sandbox test passes on dev c4588285f and fails when `ENABLE_TOOL_SANDBOX` is not saved.
All were retargeted for 3572930d3, which splits General into General, Features and Interface.
The interface default tests were retargeted for 2406ae70b, which folds the defaults into groups
and shows their count only once a default is set.
The Model Response Mode tests are red on dev 149d7289d, where every model reply in a channel fails
(open-webui/open-webui#35543).
Since 8a0ea3d55 Notes shares the user menu's Library entry with Canvas and Artifacts; after
e6e9287308 flipped Canvas and Artifacts to on by default, the two feature tests switch Notes,
Canvas and Artifacts together and check Library and all three of its sections; both pass on dev
73cc89edb. The memory limits and background memory review test passes on dev 329d62a727 (fix
6574f5ee2d, #36940) and fails before it (no UI fields or admin config keys for those settings).
"""

from __future__ import annotations

import json
import re
from typing import Callable

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.channel_chat import enable_channels, mention, model_reply
from utils.admin_settings import save
from utils.chat_ui import chat_input, close_menu, conversation, expect_reply, last_reply, send
from utils.clipboard import read_text
from utils.model_editor import section
from utils.sidebar_folders import click_folder_menu_button, folder_row, open_advanced
from utils.user_menu import settings_item, user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
CLIPBOARD = ["clipboard-read", "clipboard-write"]
QUESTION = "Is the harbour light on?"
ANSWER = "The harbour light is on."


FEATURES_PATH = "/admin/settings/features"


def feature_settings(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("switch", name="Community Sharing")).to_be_visible()
    return settings


def open_feature_settings(page: Page) -> Locator:
    page.goto(FEATURES_PATH)
    return feature_settings(page)


def default_interface_settings(page: Page) -> Locator:
    return page.get_by_role("dialog").get_by_role("button", name="Default Interface Settings")


def set_switch(scope: Locator, name: str, turn_on: bool) -> None:
    switch = scope.get_by_role("switch", name=name, exact=True)
    if (switch.get_attribute("aria-checked") == "true") != turn_on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if turn_on else "false")


def set_features(admin, **switches: bool) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**current, **switches})
    saved.raise_for_status()


def user_menu_link(name: str) -> Callable[[Page], Locator]:
    def locate(page: Page) -> Locator:
        expect(chat_input(page)).to_be_visible()
        user_menu_trigger(page).click()
        menu = page.get_by_role("menu")
        expect(settings_item(page)).to_be_visible()
        return menu.get_by_role("menuitem", name=name, exact=True)

    return locate


def sidebar_section(name: str) -> Callable[[Page], Locator]:
    def locate(page: Page) -> Locator:
        expect(chat_input(page)).to_be_visible()
        open_sidebar = page.get_by_role("button", name="Open Sidebar", exact=True)
        if open_sidebar.is_visible():
            open_sidebar.click()
        sidebar = page.get_by_role("navigation", name="Chat history")
        expect(sidebar.get_by_role("button", name="Chats", exact=True)).to_be_visible()
        return sidebar.get_by_role("button", name=name, exact=True)

    return locate


def settings_tab(name: str) -> Callable[[Page], Locator]:
    def locate(page: Page) -> Locator:
        page.goto("/?settings=general")
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_role("tab").first).to_be_visible()
        return dialog.get_by_role("tab", name=name, exact=True)

    return locate


# Library holds Notes, Canvas and Artifacts and shows while any of the three is on
LIBRARY_SECTIONS = {
    "Notes": "ENABLE_NOTES",
    "Canvas": "ENABLE_CANVAS",
    "Artifacts": "ENABLE_ARTIFACTS",
}
FEATURES = {
    "Calendar": ("ENABLE_CALENDAR", user_menu_link("Calendar")),
    "Channels": ("ENABLE_CHANNELS", sidebar_section("Channels")),
    "Folders": ("ENABLE_FOLDERS", sidebar_section("Folders")),
    "Memories": ("ENABLE_MEMORIES", settings_tab("Personalization")),
}
ALL_FEATURES = {
    **LIBRARY_SECTIONS,
    **{feature: setting for feature, (setting, _) in FEATURES.items()},
}


def library_section(page: Page, name: str) -> Locator:
    return page.get_by_role("link", name=re.compile(rf"^{name} \d+$"))


def expect_every_feature(page: Page, offered: bool) -> None:
    for feature in ("Calendar", "Channels", "Folders"):
        _, entry = FEATURES[feature]
        found = entry(page)
        if offered:
            expect(found, f"the {feature} entry").to_be_visible()
        else:
            expect(found, f"the {feature} entry").to_have_count(0)
        close_menu(page)

    library = user_menu_link("Library")(page)
    if offered:
        expect(library, "the Library entry").to_be_visible()
        library.click()
        for name in LIBRARY_SECTIONS:
            expect(library_section(page, name), f"the {name} section").to_be_visible()
    else:
        expect(library, "the Library entry").to_have_count(0)
        close_menu(page)

    _, memories_entry = FEATURES["Memories"]
    found = memories_entry(page)
    if offered:
        expect(found, "the Memories entry").to_be_visible()
    else:
        expect(found, "the Memories entry").to_have_count(0)
    close_menu(page)


def test_every_feature_switched_on_is_offered_to_a_user(page_for, admin, make_user, preserve):
    preserve("admin_config")
    set_features(admin, **{setting: False for setting in ALL_FEATURES.values()})
    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    for feature in ALL_FEATURES:
        set_switch(settings, feature, turn_on=True)
    save(settings)

    page = page_for(make_user())

    expect_every_feature(page, offered=True)


def test_every_feature_switched_off_is_withdrawn_from_a_user(page_for, admin, make_user, preserve):
    preserve("admin_config")
    set_features(admin, **{setting: True for setting in ALL_FEATURES.values()})
    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    for feature in ALL_FEATURES:
        set_switch(settings, feature, turn_on=False)
    save(settings)

    page = page_for(make_user())

    expect_every_feature(page, offered=False)


def own_message_label(page: Page, text: str) -> Locator:
    return conversation(page).locator(".user-message").get_by_text(text, exact=True)


def chat_once(page: Page, upstream) -> None:
    upstream.queue(reply.text(ANSWER, match=reply.answering(QUESTION)))
    send(page, QUESTION)
    expect_reply(page, ANSWER)


def save_bubble_default(admin_page: Page, turn_on: bool) -> None:
    defaults = default_interface_settings(admin_page)
    defaults.click()
    expect(defaults).to_have_attribute("aria-expanded", "true")
    # Visible controls has a Chat group of its own
    chat = section(defaults.locator("xpath=.."), "Chat")
    set_switch(chat, "Chat Bubble UI", turn_on=turn_on)
    expect(defaults).to_contain_text("1 settings configured")
    save(admin_page.get_by_role("dialog"))


def test_a_default_interface_setting_reaches_a_new_account(
    page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    save_bubble_default(page_for(admin, path="/admin/settings/interface"), turn_on=False)

    page = page_for(make_user())
    chat_once(page, upstream)

    expect(own_message_label(page, "You")).to_be_visible()


def test_an_accounts_own_interface_setting_wins_over_the_default(
    page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    save_bubble_default(page_for(admin, path="/admin/settings/interface"), turn_on=False)
    account = make_user()
    with account.client() as client:
        kept = client.post("/api/v1/users/user/settings/update", json={"ui": {"chatBubble": True}})
    kept.raise_for_status()

    page = page_for(account)
    chat_once(page, upstream)

    expect(conversation(page).locator(".user-message")).to_contain_text(QUESTION)
    expect(own_message_label(page, "You")).to_have_count(0)


def test_a_response_watermark_is_appended_to_a_copied_reply(
    page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    watermark = "Checked by the harbour office."
    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    settings.get_by_placeholder("Enter a watermark for the response. Leave empty for none.").fill(
        watermark
    )
    save(settings)
    page = page_for(make_user(), permissions=CLIPBOARD)
    chat_once(page, upstream)

    reply_message = page.locator("[id^='message-']:has(.chat-assistant)").last
    reply_message.hover()
    reply_message.get_by_role("button", name="Copy", exact=True).click()

    expect(page.get_by_text("Copying to clipboard was successful!")).to_be_visible()
    expect(last_reply(page)).not_to_contain_text(watermark)
    copied = read_text(page)
    assert copied.startswith(ANSWER), copied
    assert copied.rstrip().endswith(watermark), copied


@pytest.mark.parametrize(("mode", "other"), [("Thread", "channel"), ("Channel", "thread")])
def test_the_model_response_mode_decides_where_a_model_answers_in_a_channel(
    mode, other, page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    with admin.client() as client:
        enable_channels(client, reply_mode=other)
    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    settings.get_by_role("combobox", name="Model Response Mode").select_option(label=mode)
    save(settings)
    question = "How far is it to the island?"
    upstream.queue(reply.text("About six nautical miles.", match=reply.answering(question)))

    with make_user(role="admin").client() as client:
        channel_id, message_id = mention(client, reply.MOCK_MODEL_ID, question)
        answer = model_reply(client, channel_id)

    assert answer["content"] == "About six nautical miles."
    assert answer.get("parent_id") == (message_id if mode == "Thread" else None)


def test_memory_system_context_switched_off_keeps_memories_out_of_the_chat(
    page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    set_features(admin, ENABLE_MEMORIES=True, ENABLE_MEMORY_SYSTEM_CONTEXT=True)
    memory = "Keeps two rowing boats at the north quay."
    account = make_user()
    with account.client() as client:
        added = client.post("/api/v1/memories/add", json={"content": memory, "type": "user"})
    added.raise_for_status()
    page = page_for(account)
    chat_once(page, upstream)
    sent = next(filter(reply.answering(QUESTION), upstream.chat_requests()))
    assert memory in json.dumps(sent["messages"])

    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    set_switch(settings, "Memory System Context", turn_on=False)
    save(settings)
    upstream.reset()
    page.goto("/")
    chat_once(page, upstream)

    sent = next(filter(reply.answering(QUESTION), upstream.chat_requests()))
    assert memory not in json.dumps(sent["messages"])


def edit_folder_with_files(page: Page, folder_name: str, *names: str) -> Locator:
    """Open the folder's edit dialog from the sidebar and upload `names` into it."""
    expect(chat_input(page)).to_be_visible()
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    folders = sidebar.get_by_role("button", name="Folders", exact=True)
    if folders.get_attribute("aria-expanded") != "true":
        folders.click()
    row = folder_row(sidebar, folder_name)
    click_folder_menu_button(row)
    page.get_by_role("menu").get_by_role("menuitem", name="Edit").click()
    dialog = page.get_by_role("dialog")
    open_advanced(dialog)
    dialog.get_by_role("button", name=re.compile("^Knowledge")).and_(
        dialog.locator("button[aria-expanded]")
    ).click()
    with page.expect_file_chooser() as chooser:
        page.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files(
        [{"name": name, "mimeType": "text/plain", "buffer": name.encode()} for name in names]
    )
    # A row's name tooltip repeats the name when the pointer rests on it.
    menu = page.get_by_role("menu")
    for name in names:
        expect(menu.get_by_text(name, exact=True)).to_be_visible()
    expect(menu.get_by_text("Uploading")).to_have_count(0)
    menu.get_by_role("menuitem", name="Done").click()
    return dialog


def save_folder_max_file_count(admin_page: Page, count: str) -> None:
    settings = feature_settings(admin_page)
    set_switch(settings, "Folders", turn_on=True)
    settings.get_by_text("Folder Max File Count", exact=True).locator(
        "xpath=following-sibling::div//input"
    ).fill(count)
    save(settings)


def folder_files(account, folder_id: str) -> list[str]:
    with account.client() as client:
        found = client.get(f"/api/v1/folders/{folder_id}")
    found.raise_for_status()
    return sorted(item.get("name") for item in (found.json()["data"] or {}).get("files") or [])


def new_folder(account, name: str) -> str:
    with account.client() as client:
        created = client.post("/api/v1/folders/", json={"name": name})
    created.raise_for_status()
    return created.json()["id"]


def test_a_folder_max_file_count_refuses_a_folder_with_more_files(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    save_folder_max_file_count(page_for(admin, path=FEATURES_PATH), "1")
    account = make_user()
    folder_id = new_folder(account, "Harbour")
    page = page_for(account)

    dialog = edit_folder_with_files(page, "Harbour", "tides.txt", "berths.txt")
    dialog.get_by_role("button", name="Save").click()

    expect(page.get_by_text("Maximum number of files per folder is 1.")).to_be_visible()
    expect(page.get_by_text("Folder updated successfully")).to_have_count(0)
    assert folder_files(account, folder_id) == []


def test_a_folder_within_the_max_file_count_saves_its_files(page_for, admin, make_user, preserve):
    preserve("admin_config")
    save_folder_max_file_count(page_for(admin, path=FEATURES_PATH), "2")
    account = make_user()
    folder_id = new_folder(account, "Harbour")
    page = page_for(account)

    dialog = edit_folder_with_files(page, "Harbour", "tides.txt", "berths.txt")
    dialog.get_by_role("button", name="Save").click()

    expect(page.get_by_text("Folder updated successfully")).to_be_visible()
    assert folder_files(account, folder_id) == ["berths.txt", "tides.txt"]


def test_a_chat_read_limit_is_saved_kept_after_a_reload_and_cleared(page_for, admin, preserve):
    preserve("admin_config")
    set_features(admin, VIEW_CHAT_MAX_CHARS=None)
    settings = feature_settings(page_for(admin, path=FEATURES_PATH))
    limit = settings.get_by_label("Chat Read Limit")
    expect(limit).to_have_value("")
    limit.fill("4000")
    save(settings)
    with admin.client() as client:
        assert client.get(ADMIN_CONFIG).json()["VIEW_CHAT_MAX_CHARS"] == 4000

    reopened = feature_settings(page_for(admin, path=FEATURES_PATH))
    limit = reopened.get_by_label("Chat Read Limit")
    expect(limit).to_have_value("4000")
    limit.fill("")
    save(reopened)

    with admin.client() as client:
        cleared = client.get(ADMIN_CONFIG).json()["VIEW_CHAT_MAX_CHARS"]
    assert cleared is None, f"clearing the field saved {cleared!r} in place of no limit"


def test_tool_sandbox_toggles_on_and_off_and_persists_across_reloads(page_for, admin, preserve):
    preserve("admin_config")
    set_features(admin, ENABLE_TOOL_SANDBOX=False, TOOL_SANDBOX_ENGINE="monty")
    admin_page = page_for(admin, path=FEATURES_PATH)
    settings = feature_settings(admin_page)
    sandbox_switch = settings.get_by_role("switch", name="Tool Sandbox", exact=True)
    engine_select = settings.get_by_role("combobox", name="Sandbox Engine", exact=True)
    expect(sandbox_switch).to_have_attribute("aria-checked", "false")
    expect(engine_select).to_have_count(0)

    set_switch(settings, "Tool Sandbox", turn_on=True)
    expect(engine_select).to_be_visible()
    expect(engine_select).to_have_value("monty")
    save(settings)

    with admin.client() as client:
        enabled_config = client.get(ADMIN_CONFIG).json()
    assert enabled_config["ENABLE_TOOL_SANDBOX"] is True, enabled_config
    assert enabled_config["TOOL_SANDBOX_ENGINE"] == "monty", enabled_config

    reopened = open_feature_settings(admin_page)
    expect(
        reopened.get_by_role("switch", name="Tool Sandbox", exact=True),
        "Tool Sandbox did not stay on after reload",
    ).to_have_attribute("aria-checked", "true")
    expect(reopened.get_by_role("combobox", name="Sandbox Engine", exact=True)).to_have_value(
        "monty"
    )

    set_switch(reopened, "Tool Sandbox", turn_on=False)
    expect(reopened.get_by_role("combobox", name="Sandbox Engine", exact=True)).to_have_count(0)
    save(reopened)

    with admin.client() as client:
        disabled_config = client.get(ADMIN_CONFIG).json()
    assert disabled_config["ENABLE_TOOL_SANDBOX"] is False, disabled_config

    reloaded = open_feature_settings(admin_page)
    expect(
        reloaded.get_by_role("switch", name="Tool Sandbox", exact=True),
        "Tool Sandbox did not stay off after reload",
    ).to_have_attribute("aria-checked", "false")
    expect(reloaded.get_by_role("combobox", name="Sandbox Engine", exact=True)).to_have_count(0)


@pytest.mark.regression
def test_memory_limits_and_background_review_save_reload_and_cap_memory_context(
    page_for, admin, make_user, upstream, preserve
):
    preserve("admin_config")
    set_features(
        admin,
        ENABLE_MEMORIES=True,
        ENABLE_MEMORY_SYSTEM_CONTEXT=True,
        ENABLE_MEMORY_BACKGROUND_REVIEW=False,
        MEMORIES_REVIEW_INTERVAL_TURNS=10,
        MEMORIES_USER_CHAR_LIMIT=2000,
        MEMORIES_CONTEXT_CHAR_LIMIT=2000,
    )

    admin_page = page_for(admin, path=FEATURES_PATH)
    settings = feature_settings(admin_page)
    user_limit = settings.get_by_label("User Memory Limit", exact=True)
    context_limit = settings.get_by_label("Context Memory Limit", exact=True)
    review_switch = settings.get_by_role("switch", name="Background Memory Review", exact=True)
    expect(user_limit).to_have_value("2000")
    expect(context_limit).to_have_value("2000")
    expect(review_switch).to_have_attribute("aria-checked", "false")
    expect(settings.get_by_label("Memory Review Interval", exact=True)).to_have_count(0)

    user_limit.fill("260")
    context_limit.fill("350")
    set_switch(settings, "Background Memory Review", turn_on=True)
    interval_input = settings.get_by_label("Memory Review Interval", exact=True)
    expect(interval_input).to_be_visible()
    interval_input.fill("4")
    save(settings)

    with admin.client() as client:
        stored = client.get(ADMIN_CONFIG).json()
    assert stored["MEMORIES_USER_CHAR_LIMIT"] == 260, stored
    assert stored["MEMORIES_CONTEXT_CHAR_LIMIT"] == 350, stored
    assert stored["ENABLE_MEMORY_BACKGROUND_REVIEW"] is True, stored
    assert stored["MEMORIES_REVIEW_INTERVAL_TURNS"] == 4, stored

    reopened = open_feature_settings(admin_page)
    expect(reopened.get_by_label("User Memory Limit", exact=True)).to_have_value("260")
    expect(reopened.get_by_label("Context Memory Limit", exact=True)).to_have_value("350")
    expect(
        reopened.get_by_role("switch", name="Background Memory Review", exact=True)
    ).to_have_attribute("aria-checked", "true")
    expect(reopened.get_by_label("Memory Review Interval", exact=True)).to_have_value("4")

    # Confirm the saved User Memory Limit actually caps user memories injected into chat
    account = make_user()
    first_marker = "NORTH_QUAY_MEMORY_ALPHA"
    second_marker = "SOUTH_PIER_MEMORY_OMEGA"
    padding = " harbour logbook entry" * 10
    with account.client() as client:
        for text in (f"{first_marker}{padding}", f"{second_marker}{padding}"):
            added = client.post("/api/v1/memories/add", json={"content": text, "type": "user"})
            added.raise_for_status()

    upstream.reset()
    chat_once(page_for(account), upstream)
    sent_payload = json.dumps(
        next(filter(reply.answering(QUESTION), upstream.chat_requests()))["messages"]
    )
    included = [marker for marker in (first_marker, second_marker) if marker in sent_payload]
    assert len(included) == 1, (
        f"expected User Memory Limit (260) to fit only one ~240-char memory, got {included!r}"
    )

    # Turning off the parent switches hides their dependent inputs and persists
    set_switch(reopened, "Memory System Context", turn_on=False)
    expect(reopened.get_by_label("User Memory Limit", exact=True)).to_have_count(0)
    expect(reopened.get_by_label("Context Memory Limit", exact=True)).to_have_count(0)
    set_switch(reopened, "Background Memory Review", turn_on=False)
    expect(reopened.get_by_label("Memory Review Interval", exact=True)).to_have_count(0)
    save(reopened)

    with admin.client() as client:
        disabled = client.get(ADMIN_CONFIG).json()
    assert disabled["ENABLE_MEMORY_BACKGROUND_REVIEW"] is False, disabled
