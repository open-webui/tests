"""Journey: a person on a phone signs in, finds their way through the sidebar drawer and chats.

On a 390 by 844 touch screen the sign-in form fits and leads to the chat with the message box and
its buttons on the screen. The sidebar is a drawer: its button and a swipe from the left open it
over the chat, and its close button, a tap on the dimmed chat and a swipe back close it again; a
vertical drag leaves it shut, and picking a chat in it opens the chat and closes the drawer. Enter
on a touch keyboard starts a new line, so a message goes with the send button, and the reply streams
in with Stop on the screen until it is done. The model selector fits the screen and the model picked
there answers the next message. The + menu attaches a file and, with Capture > Camera, a photo
from the camera, and both reach the model. The buttons under the latest reply sit on the screen; its
Regenerate menu tries again with a version switcher, Edit saves a corrected reply (that it is stored
is checked in the desktop edit test), and the header's chat menu and a chat row's menu in the drawer
fit the screen, their Download choices too. Every control is tapped only after it is shown to lie on
the screen with nothing covering it. The buttons under earlier messages and a question's Edit show
on hover, which the emulated touch screen never sets, so they are left out.

The dimmed chat test was retargeted for 3cda94d40, which widens the drawer to the screen less 40
pixels: it taps the middle of that strip.
The photo test was retargeted for 2ca21e5f2, which turns Capture into a submenu holding Camera.

The two Download choices tests are red on dev ebc6add67: on a screen this narrow the choices open
beside the menu, past the left edge of the screen, with their names cut off
(open-webui/open-webui#32015, fixed by f7727e24b).

Leaving the drawer for another page shuts it (f94747246e, #36621): a team joined from the Teams
section's + or created there opens with the drawer shut, and so does a channel created there. A
notification opened from the drawer shuts the drawer and the notifications, so the drawer opens on
the chats next time. The team and notification tests pass on the dev 929085ab4 build and are red
on that build with those closes undone (the drawer stays open over the team, and opens on the
notifications again). The channel test passes there too, as a channel opens as a page tab, which
shut the drawer before the fix as well.

With the drawer shut, the sidebar button counts unread notifications (ed241de3d, #36640): it
reads Open Sidebar with nothing unread, shows 1 and adds "Notifications (1)" to its name as soon
as a mention arrives, the drawer's Notifications button takes over the count, and the count is
gone once the notification is opened. Passes on the dev 929085a build, red on a copy of it
without the count on the button.
"""

from __future__ import annotations

import base64
import re
import uuid

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from conftest import AppConfig
from harness import upstream as reply
from harness.channel_quotes import enable_channels, group_channel, post_message
from harness.chat import ask
from harness.comments import mention
from harness.python_tools import EVERYONE_READS
from harness.teams import create_team, enable_teams, team_creator
from harness.upstream import MOCK_MODEL_ID
from utils.cached_chat import this_turns_tool_results
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, stop_button
from utils.menus import late_menu_entry
from utils.model_selector import model_search
from utils.phone import (
    PHONE,
    SCREEN,
    expect_off_screen,
    expect_on_screen,
    send_button,
    send_by_tapping,
    swipe,
    tap_on_screen,
)
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CUT_OFF = "the Download choices open past the edge of the screen (open-webui/open-webui#32015)"

# a 2x2 red PNG
RED_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAAAABJRU5E"
    "rkJggg=="
)


@pytest.fixture
def phone(page_for, make_user) -> Page:
    page = page_for(make_user(), **PHONE)
    expect_on_screen(chat_input(page))
    return page


@pytest.fixture
def signed_out_phone(browser: Browser, config: AppConfig):
    context = browser.new_context(base_url=config.base_url, **PHONE)
    context.set_default_timeout(config.default_timeout)
    yield context.new_page()
    context.close()


def sidebar(page: Page) -> Locator:
    return page.get_by_role("navigation", name="Chat history")


def sidebar_new_chat(page: Page) -> Locator:
    # the logo link is named New Chat too; this is the labelled entry under it
    return sidebar(page).get_by_role("link", name="New Chat").filter(has_text="New Chat")


def open_sidebar_button(page: Page) -> Locator:
    return page.get_by_role("button", name="Open Sidebar").last


def expect_sidebar_open(page: Page) -> None:
    for entry in (
        sidebar_new_chat(page),
        sidebar(page).get_by_role("button", name="Search"),
        user_menu_trigger(page),
    ):
        expect_on_screen(entry)


def expect_sidebar_closed(page: Page) -> None:
    expect_off_screen(sidebar_new_chat(page))
    expect_on_screen(open_sidebar_button(page))


def whole_reply(page: Page) -> Locator:
    """The latest reply with the buttons under it."""
    return last_reply(page).locator("xpath=ancestor::*[starts-with(@id, 'message-')][1]")


def ask_by_tapping(page: Page, upstream, question: str, answer: str) -> None:
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send_by_tapping(page, question)
    expect_reply(page, answer)


def request_answering(upstream, question: str) -> dict:
    [request] = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    return request


def open_plus_menu(page: Page) -> Locator:
    composer = chat_input(page).locator("xpath=ancestor::form[1]")
    tap_on_screen(composer.get_by_role("button", name="More", exact=True))
    menu = page.get_by_role("menu")
    expect_on_screen(menu.get_by_role("menuitem", name="Upload Files"))
    return menu


# --------------------------------------------------------------------------- signing in


def test_signing_in_on_a_phone_opens_the_chat_with_the_composer_on_screen(
    signed_out_phone, make_user
):
    account = make_user()
    page = signed_out_phone
    page.goto("/auth")
    email = page.get_by_label("Email")
    password = page.get_by_label("Password", exact=True)
    sign_in = page.get_by_role("button", name="Sign in", exact=True)
    for field in (email, password, sign_in):
        expect_on_screen(field)

    email.tap()
    page.keyboard.type(account.email)
    password.tap()
    page.keyboard.type(account.password)
    sign_in.tap()

    box = chat_input(page)
    expect_on_screen(box)
    composer = box.locator("xpath=ancestor::form[1]")
    for button in ("More", "Voice mode"):
        expect_on_screen(composer.get_by_role("button", name=button, exact=True))
    expect_on_screen(page.get_by_role("button", name=f"Selected model: {MOCK_MODEL_ID}"))
    expect_on_screen(open_sidebar_button(page))
    scroll_width = page.evaluate("document.documentElement.scrollWidth")
    assert scroll_width <= SCREEN["width"], f"the chat scrolls sideways ({scroll_width}px wide)"


# --------------------------------------------------------------------------- the sidebar drawer


def test_the_sidebar_button_opens_the_drawer_and_its_close_button_shuts_it(phone):
    expect_sidebar_closed(phone)

    tap_on_screen(open_sidebar_button(phone))
    expect_sidebar_open(phone)
    tap_on_screen(sidebar(phone).get_by_role("button", name="Close Sidebar"))
    expect_sidebar_closed(phone)


def test_a_tap_on_the_dimmed_chat_shuts_the_drawer(phone):
    tap_on_screen(open_sidebar_button(phone))
    expect_sidebar_open(phone)
    drawer = sidebar(phone).bounding_box()
    drawer_right = drawer["x"] + drawer["width"]
    # the drawer is the screen less 40 pixels, enough for a finger
    assert SCREEN["width"] - drawer_right >= 40, (
        f"the drawer leaves no chat to tap (it ends at {drawer_right} of {SCREEN['width']})"
    )

    phone.touchscreen.tap((drawer_right + SCREEN["width"]) // 2, SCREEN["height"] // 2)
    expect_sidebar_closed(phone)


def test_a_swipe_from_the_left_opens_the_drawer_and_a_swipe_back_shuts_it(phone):
    swipe(phone, (40, 200), (330, 200))
    expect_sidebar_open(phone)

    swipe(phone, (220, 300), (10, 300))
    expect_sidebar_closed(phone)


def test_a_vertical_drag_leaves_the_drawer_shut(phone):
    swipe(phone, (60, 150), (200, 700))

    expect_sidebar_closed(phone)


def test_picking_a_chat_in_the_drawer_opens_it_and_shuts_the_drawer(page_for, make_user, upstream):
    account = make_user()
    title_word = f"Kestrel {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("They hover in the wind.", match=reply.answering(title_word)))
    with account.client() as client:
        turn, _ = ask(client, f"{title_word}: how do they hunt?")
        client.post(
            f"/api/v1/chats/{turn.chat_id}", json={"chat": {"title": title_word}}
        ).raise_for_status()
    page = page_for(account, **PHONE)
    expect_on_screen(chat_input(page))

    tap_on_screen(open_sidebar_button(page))
    tap_on_screen(sidebar(page).get_by_role("link", name=title_word))

    expect(page).to_have_url(re.compile(turn.chat_id))
    expect_reply(page, "They hover in the wind.")
    expect_sidebar_closed(page)
    expect_on_screen(conversation(page).get_by_text("They hover in the wind."))


# --------------------------------------------------------------------------- chatting


def test_enter_starts_a_new_line_and_the_send_button_sends_both_lines(phone, upstream):
    question = f"two lines {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Both lines arrived.", match=reply.answering(question)))
    tap_on_screen(chat_input(phone))
    phone.keyboard.type(question)
    phone.keyboard.press("Enter")
    phone.keyboard.type("and the second line")
    # a sent message would have emptied the box before the second line was typed
    expect(chat_input(phone)).to_contain_text(question)
    expect(conversation(phone).locator(".chat-user")).to_have_count(0)

    tap_on_screen(send_button(phone))
    expect_reply(phone, "Both lines arrived.")
    sent = reply.conversation(request_answering(upstream, question))[-1]["content"]
    assert re.search(rf"{question}\n+and the second line", str(sent)), sent


def test_a_streamed_reply_shows_stop_on_screen_until_it_is_done(phone, upstream):
    question = f"count slowly {uuid.uuid4().hex[:6]}"
    pieces = ["One, ", "two, ", "three, ", "four, ", "five, ", "six. ", "Done counting."]
    upstream.queue(reply.text(pieces, chunk_delay=0.4, match=reply.answering(question)))
    send_by_tapping(phone, question)

    expect(last_reply(phone)).to_contain_text("One,")
    expect_on_screen(stop_button(phone))
    expect_reply(phone, "Done counting.")
    expect(stop_button(phone)).to_have_count(0)
    expect_on_screen(last_reply(phone).get_by_text("Done counting."))
    expect_on_screen(chat_input(phone))


def test_the_model_picked_in_the_selector_answers_the_next_message(phone, admin, upstream):
    marker = f"Speak like a lighthouse keeper {uuid.uuid4().hex[:6]}"
    model_name = f"Keeper {uuid.uuid4().hex[:6]}"
    form = {
        "id": f"keeper-{uuid.uuid4().hex[:8]}",
        "base_model_id": MOCK_MODEL_ID,
        "name": model_name,
        "meta": {},
        "params": {"system": marker},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        client.post("/api/v1/models/create", json=form).raise_for_status()
    try:
        phone.reload()
        tap_on_screen(phone.get_by_role("button", name=f"Selected model: {MOCK_MODEL_ID}"))
        search = model_search(phone)
        expect_on_screen(search)
        search.fill(model_name)
        option = phone.get_by_role("listbox", name="Available models").get_by_role(
            "option", name=f"Select {model_name} model"
        )
        tap_on_screen(option)

        expect_on_screen(phone.get_by_role("button", name=f"Selected model: {model_name}"))
        question = f"who are you {uuid.uuid4().hex[:6]}"
        ask_by_tapping(phone, upstream, question, "I keep the light.")
        system = request_answering(upstream, question)["messages"][0]
        assert system == {"role": "system", "content": marker}, system
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": form["id"]})


def test_a_file_from_the_plus_menu_reaches_the_model(phone, upstream):
    menu = open_plus_menu(phone)
    with phone.expect_file_chooser() as chooser:
        tap_on_screen(menu.get_by_role("menuitem", name="Upload Files"))
    chooser.value.set_files(
        {"name": "tides.txt", "mimeType": "text/plain", "buffer": b"High tide comes at noon."}
    )
    attached = phone.get_by_role("button").filter(has_text="tides.txt")
    expect_on_screen(attached)

    question = f"when is high tide {uuid.uuid4().hex[:6]}"
    # File Context is off with native function calling, so the model reads the file with its tools
    upstream.queue(
        reply.tool_call("grep_chat_files", {"pattern": "tide"}, match=reply.answering(question))
    )
    ask_by_tapping(phone, upstream, question, "At noon.")
    *_, answered = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    found = this_turns_tool_results(answered)
    assert "High tide comes at noon." in str(found), found


def test_capture_opens_the_camera_and_the_photo_reaches_the_model(phone, upstream):
    menu = open_plus_menu(phone)
    tap_on_screen(menu.get_by_role("menuitem", name="Capture"))
    camera_item = menu.get_by_role("menuitem", name="Camera")
    expect_on_screen(camera_item)
    with phone.expect_file_chooser() as chooser:
        tap_on_screen(camera_item)
    camera = chooser.value.element
    assert camera.get_attribute("capture") == "environment", "Capture opened no camera"
    chooser.value.set_files({"name": "photo.png", "mimeType": "image/png", "buffer": RED_PNG})
    expect_on_screen(phone.get_by_role("button", name="Show image preview"))

    question = f"what colour is it {uuid.uuid4().hex[:6]}"
    ask_by_tapping(phone, upstream, question, "Red.")
    content = reply.conversation(request_answering(upstream, question))[-1]["content"]
    images = [part for part in content if part.get("type") == "image_url"]
    assert len(images) == 1, content


# --------------------------------------------------------------------------- reply actions


def test_the_buttons_under_the_latest_reply_are_on_screen(phone, upstream):
    ask_by_tapping(phone, upstream, f"say hello {uuid.uuid4().hex[:6]}", "Hello there.")

    for name in ("Edit", "Copy", "Good Response", "Bad Response", "Regenerate", "Fork chat"):
        expect_on_screen(whole_reply(phone).get_by_role("button", name=name).last)


def test_try_again_from_the_regenerate_menu_adds_a_version(phone, upstream):
    question = f"name a river {uuid.uuid4().hex[:6]}"
    ask_by_tapping(phone, upstream, question, "The Danube.")
    upstream.queue(reply.text("The Mekong.", match=reply.answering(question)))

    tap_on_screen(whole_reply(phone).get_by_role("button", name="Regenerate").last)
    menu = phone.get_by_role("dialog", name="Regenerate", exact=True)
    for entry in ("Try Again", "Add Details", "More Concise"):
        expect_on_screen(menu.get_by_role("menuitem", name=entry))
    expect_on_screen(menu.get_by_placeholder("Suggest a change"))
    tap_on_screen(menu.get_by_role("menuitem", name="Try Again"))

    expect_reply(phone, "The Mekong.")
    expect_on_screen(conversation(phone).get_by_text("2/2"))
    tap_on_screen(conversation(phone).get_by_role("button", name="Previous message"))
    expect_reply(phone, "The Danube.")


def test_an_edited_reply_is_saved_from_the_phone(phone, upstream):
    ask_by_tapping(phone, upstream, f"spell it {uuid.uuid4().hex[:6]}", "Recieve")

    tap_on_screen(whole_reply(phone).get_by_role("button", name="Edit").last)
    editor = last_reply(phone).locator("textarea")
    expect_on_screen(editor)
    editor.fill("Receive")
    tap_on_screen(last_reply(phone).get_by_role("button", name="Save", exact=True))

    expect_reply(phone, "Receive")
    expect(conversation(phone).get_by_text("Recieve")).to_have_count(0)


def test_the_chat_menu_in_the_header_fits_the_screen(phone, upstream):
    ask_by_tapping(phone, upstream, f"a short chat {uuid.uuid4().hex[:6]}", "Short indeed.")

    tap_on_screen(phone.get_by_role("button", name="Chat actions").last)
    menu = phone.get_by_role("menu")
    for entry in ("Share", "Download", "Copy", "Archive", "Delete"):
        expect_on_screen(menu.get_by_role("menuitem", name=entry))


def test_the_download_choices_of_the_chat_menu_fit_the_screen(phone, upstream):
    ask_by_tapping(phone, upstream, f"keep a copy {uuid.uuid4().hex[:6]}", "Copy kept.")
    tap_on_screen(phone.get_by_role("button", name="Chat actions").last)
    download = phone.get_by_role("menu").get_by_role("menuitem", name="Download")
    expect_on_screen(download)

    # the click of a tap, without the emulated pointer leaving the trigger afterwards
    download.dispatch_event("click")

    for choice in ("Export chat (.json)", "Plain text (.txt)", "PDF document (.pdf)"):
        expect_on_screen(phone.get_by_role("menuitem", name=choice), CUT_OFF)


def open_chat_row_menu(page_for, make_user, upstream) -> tuple[Page, Locator]:
    """A drawer listing one chat, with that chat's menu open."""
    account = make_user()
    upstream.queue(reply.text("Plenty of herons.", match=reply.answering("herons")))
    with account.client() as client:
        ask(client, "any herons today?")
    page = page_for(account, **PHONE)
    expect_on_screen(chat_input(page))
    tap_on_screen(open_sidebar_button(page))
    # the menu trigger wraps the row's button of the same name
    tap_on_screen(
        sidebar(page)
        .locator("#sidebar-chat-group")
        .get_by_role("button", name="More", exact=True)
        .last
    )
    return page, page.get_by_role("menu")


def test_a_chat_rows_menu_in_the_drawer_fits_the_screen(page_for, make_user, upstream):
    _, menu = open_chat_row_menu(page_for, make_user, upstream)

    for entry in ("Share", "Download", "Rename", "Pin", "Clone", "Archive", "Delete"):
        expect_on_screen(menu.get_by_role("menuitem", name=entry, exact=True))


def test_the_download_choices_of_a_chat_rows_menu_fit_the_screen(page_for, make_user, upstream):
    page, menu = open_chat_row_menu(page_for, make_user, upstream)
    download = menu.get_by_role("menuitem", name="Download", exact=True)
    expect_on_screen(download)

    # the click of a tap, without the emulated pointer leaving the trigger afterwards
    download.dispatch_event("click")

    for choice in ("Export chat (.json)", "Plain text (.txt)", "PDF document (.pdf)"):
        expect_on_screen(page.get_by_role("menuitem", name=choice), CUT_OFF)


# --------------------------------------------------------------------------- leaving the drawer


def chat_history(page: Page) -> Locator:
    # the drawer is named after the list it shows, the chats or the notifications
    return page.get_by_role("navigation", name=re.compile(r"^(Chat history|Notifications)$"))


def channel_box(page: Page) -> Locator:
    # on a phone the chat's box behind the channel's tab still counts as visible
    return page.locator("[id^='channel-input-'][id$='-main']")


def team_heading(page: Page, name: str) -> Locator:
    return page.get_by_role("heading", name=name, exact=True, level=2)


def unfolded_section(page: Page, name: str) -> Locator:
    """The drawer with one of its sections unfolded and done sliding open."""
    heading = sidebar(page).get_by_role("button", name=name, exact=True)
    expect_on_screen(heading)
    if heading.get_attribute("aria-expanded") == "false":
        heading.tap()
    expect(heading).to_have_attribute("aria-expanded", "true")
    heading.evaluate(
        "heading => Promise.allSettled(document.getAnimations().map((a) => a.finished))"
    )
    return sidebar(page)


def test_a_team_joined_or_created_in_the_drawer_opens_with_the_drawer_shut(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    enable_teams(admin)
    suffix = uuid.uuid4().hex[:6]
    joinable = create_team(
        team_creator(admin, make_user), name=f"Open door {suffix}", is_private=False
    )
    page = page_for(team_creator(admin, make_user), **PHONE)
    expect_on_screen(chat_input(page))

    tap_on_screen(open_sidebar_button(page))
    tap_on_screen(unfolded_section(page, "Teams").get_by_role("button", name="Add", exact=True))
    tap_on_screen(late_menu_entry(page.get_by_role("menu"), joinable["name"]))
    expect(page).to_have_url(re.compile(rf"/teams/{joinable['id']}$"))
    expect_sidebar_closed(page)
    expect_on_screen(team_heading(page, joinable["name"]))

    created = f"Night shift {suffix}"
    tap_on_screen(open_sidebar_button(page))
    tap_on_screen(unfolded_section(page, "Teams").get_by_role("button", name="Add", exact=True))
    tap_on_screen(late_menu_entry(page.get_by_role("menu"), "Create Team"))
    creating = page.get_by_role("dialog", name="Create Team")
    creating.get_by_label("Name", exact=True).fill(created)
    tap_on_screen(creating.get_by_role("button", name="Save", exact=True))
    expect(page).to_have_url(re.compile(r"/teams/[0-9a-f-]+$"))
    expect_sidebar_closed(page)
    expect_on_screen(team_heading(page, created))


def test_a_channel_created_in_the_drawer_opens_with_the_drawer_shut(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    enable_channels(admin)
    page = page_for(make_user(), **PHONE)
    expect_on_screen(chat_input(page))

    tap_on_screen(open_sidebar_button(page))
    channels = unfolded_section(page, "Channels")
    tap_on_screen(channels.get_by_role("button", name="Create Channel"))
    creating = page.get_by_role("dialog").filter(has_text="Create Channel")
    creating.get_by_placeholder("new-channel").fill(f"tide-watch-{uuid.uuid4().hex[:6]}")
    tap_on_screen(creating.get_by_role("button", name="Create", exact=True))

    expect(page).to_have_url(re.compile(r"/channels/[0-9a-f-]+"))
    expect_off_screen(sidebar_new_chat(page), "the drawer stayed open over the new channel")
    expect_on_screen(channel_box(page))


def test_a_notification_opened_in_the_drawer_shuts_the_drawer_and_the_notifications(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    enable_channels(admin)
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config").json()
        saved = client.post(
            "/api/v1/auths/admin/config", json={**current, "ENABLE_NOTIFICATIONS": True}
        )
    assert saved.status_code == 200, saved.text
    caller, called = make_user(), make_user()
    channel_id = group_channel(caller, called)
    text = f"the ferry is late {uuid.uuid4().hex[:6]}"
    post_message(caller, channel_id, f"{mention(called)} {text}")
    page = page_for(called, **PHONE)
    expect_on_screen(chat_input(page))

    tap_on_screen(open_sidebar_button(page))
    tap_on_screen(sidebar(page).get_by_role("button", name="Notifications (1)"))
    inbox = page.get_by_role("region", name="Notifications")
    tap_on_screen(inbox.get_by_role("button").filter(has_text="mentioned you"))

    expect(page).to_have_url(re.compile(rf"/channels/{channel_id}"))
    # the mention opens in its thread, over the channel
    expect_on_screen(page.locator("[id^='message-']").filter(has_text=text).last)
    expect_off_screen(chat_history(page), "the drawer stayed open over the notification's page")
    # the channel fills the Tabs drawer, which is shut to reach the sidebar again
    tap_on_screen(page.get_by_role("dialog", name="Tabs").get_by_role("button", name="Hide tabs"))
    tap_on_screen(open_sidebar_button(page))
    expect(inbox, "the drawer opened on the notifications again, not the chats").to_be_hidden()
    expect_on_screen(sidebar_new_chat(page))


def header_sidebar_button(page: Page, name: str) -> Locator:
    return page.get_by_role("button", name=name, exact=True).last


def test_the_sidebar_button_counts_unread_notifications_while_the_drawer_is_shut(
    page_for, make_user, admin, preserve
):
    """ed241de3d (#36640): on a phone with the drawer shut, unread notifications showed nowhere."""
    preserve("admin_config")
    enable_channels(admin)
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config").json()
        saved = client.post(
            "/api/v1/auths/admin/config", json={**current, "ENABLE_NOTIFICATIONS": True}
        )
    assert saved.status_code == 200, saved.text
    caller, called = make_user(), make_user()
    channel_id = group_channel(caller, called)
    page = page_for(called, **PHONE)
    expect_on_screen(chat_input(page))
    quiet = header_sidebar_button(page, "Open Sidebar")
    expect_on_screen(quiet)
    expect(quiet, "the sidebar button shows a count with nothing unread").to_have_text("")

    text = f"the pilot boat is out {uuid.uuid4().hex[:6]}"
    post_message(caller, channel_id, f"{mention(called)} {text}")
    counted = header_sidebar_button(page, "Open Sidebar · Notifications (1)")
    expect(counted, "the sidebar button shows no unread count").to_have_text("1")
    # the mention's toast lies over the header
    tap_on_screen(page.get_by_role("button", name="Dismiss notification"))
    expect(page.locator("[data-sonner-toast]")).to_have_count(0)
    expect_on_screen(counted)

    tap_on_screen(counted)
    drawer_count = sidebar(page).get_by_role("button", name="Notifications (1)")
    expect_on_screen(drawer_count)
    tap_on_screen(drawer_count)
    inbox = page.get_by_role("region", name="Notifications")
    tap_on_screen(inbox.get_by_role("button").filter(has_text="mentioned you"))
    expect(page).to_have_url(re.compile(rf"/channels/{channel_id}"))
    expect_off_screen(chat_history(page), "the drawer stayed open over the notification's page")

    # the channel fills the Tabs drawer, which is shut to reach the chat's header again
    tap_on_screen(page.get_by_role("dialog", name="Tabs").get_by_role("button", name="Hide tabs"))
    expect(counted, "the sidebar button still counts the opened notification").to_have_count(0)
    read = header_sidebar_button(page, "Open Sidebar")
    expect_on_screen(read)
    expect(read, "the sidebar button still counts the opened notification").to_have_text("")
