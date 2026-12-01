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

The expanded message box is a sheet rising from the bottom of the screen. A slow drag down on its
title past a third of the screen or a quick flick closes it, a short drag springs it back and the
draft can still be typed in, and a drag after a long press leaves it in place. In a long draft
scrolled down, a drag on its title scrolls the draft back up and leaves it open; only once the
draft is at its top does the same drag close it.

Discriminates: passes on the ebc6add67 build apart from the two Download choices tests (red, see
below). In frontend builds of ebc6add67: with the swipe panel ignoring touch the swipe test goes
red, with a vertical drag taken for a sideways swipe the vertical drag test, with the drawer's Close
Sidebar button or the dimmed chat doing nothing on a tap the button and dimmed chat tests, with a
picked chat leaving the drawer open the picking test, with Capture opening the screen capture on a
phone the photo test, with a chat row's menu shown on hover only the row menu test, and with Enter
sending from the message box on a touch screen the new line test (the box empties before the second
line). In a frontend build whose phone layout is 480 pixels wide (wider than the screen, so controls
on the right fall off it), the sign-in, streaming, reply button, Try Again, Edit and header menu
tests go red. In a backend copy whose model create drops `params` the model selector test goes red,
and in one that leaves the chat's files out of the request the file test.
The four expanded message box tests pass on the 26fc1ae6f build. In a frontend build of dev
b1c40acbb, which closes the sheet only with its button, the closing and scrolling tests go red at
the drag that has to close it; the short drag and long press tests pass there, as nothing moves.
The flick, scrolled content and long press guards were not undone in builds of their own. Each
test pins its guard by construction instead: the flick is short of the closing distance, so only
its speed can close the sheet, and the drags over scrolled content and after a long press go past
that distance, so without the guard they would close it.

The dimmed chat test was retargeted for 3cda94d40, which widens the drawer to the screen less 40
pixels: it taps the middle of that strip.
The photo test was retargeted for 2ca21e5f2, which turns Capture into a submenu holding Camera.

The two Download choices tests are red on dev ebc6add67: on a screen this narrow the choices open
beside the menu, past the left edge of the screen, with their names cut off
(open-webui/open-webui#32015, fixed by f7727e24b).

On a screen with a 34 pixel bottom safe area, as an iPhone has for its home indicator, the send
button and the sidebar's user button keep clear of the indicator line drawn in it, and without one
they stay where they were (open-webui/open-webui#35409).

Discriminates: passes on dev f28453104 (after 851d90c50), where the send button sits 34 and the
user button 23 pixels above the foot of the screen; on c2bbab6cf the user button sits 12 pixels
above it, on the line.
"""

from __future__ import annotations

import base64
import re
import uuid

import pytest
from playwright.sync_api import Browser, Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from conftest import AppConfig
from harness import upstream as reply
from harness.chat import ask
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from utils.cached_chat import this_turns_tool_results
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, stop_button
from utils.model_selector import model_search
from utils.phone import (
    PHONE,
    SCREEN,
    SETTLE_MS,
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

SHORT_DRAFT = ["a draft", "over three", "lines"]
LONG_DRAFT = [f"draft line {number}" for number in range(1, 46)]
# a finger on the box's left margin, beside the text, where a drag only scrolls
MARGIN_X = 8

OPENED = (
    "(dialog) => dialog.getAnimations().every((animation) => animation.playState === 'finished')"
)
BACK_IN_PLACE = "([title, top]) => Math.abs(title.getBoundingClientRect().top - top) < 1"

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
    tap_on_screen(page.get_by_role("button", name="More", exact=True).last)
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

    expect_on_screen(chat_input(page))
    for button in ("More", "Voice mode"):
        expect_on_screen(page.get_by_role("button", name=button, exact=True).last)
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


# ---------------------------------------------------------------- the expanded message box


def type_draft(page: Page, lines: list[str]) -> None:
    tap_on_screen(chat_input(page))
    for index, line in enumerate(lines):
        if index:
            page.keyboard.press("Enter")
        page.keyboard.type(line)


def open_expanded_input(page: Page) -> Locator:
    tap_on_screen(page.get_by_role("button", name="Expand input"))
    sheet = page.get_by_role("dialog", name="Input")
    expect(sheet).to_be_visible()
    # a drag during the sheet's rise is not handled
    page.wait_for_function(OPENED, arg=sheet.element_handle(), timeout=SETTLE_MS)
    return sheet


def sheet_title(sheet: Locator) -> Locator:
    return sheet.get_by_text("Input", exact=True)


def drag_down(
    page: Page,
    start: Locator | tuple[float, float],
    distance: float,
    seconds: float,
    hold: float = 0.0,
) -> None:
    if isinstance(start, Locator):
        box = start.bounding_box()
        start = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    # the browser holds back a drag's first 36 pixels, and a start slower than 200ms is a long press
    swipe(page, start, (start[0], start[1] + distance), steps=20, seconds=seconds, hold=hold)


def test_a_drag_down_or_a_flick_closes_the_expanded_message_box(phone):
    type_draft(phone, SHORT_DRAFT)
    sheet = open_expanded_input(phone)

    drag_down(phone, sheet_title(sheet), SCREEN["height"] / 2, seconds=1.2)
    expect(sheet, "a slow drag down past half the screen left the box open").to_have_count(0)

    sheet = open_expanded_input(phone)
    # short of a third of the screen, so only its speed closes it
    drag_down(phone, sheet_title(sheet), 120, seconds=0.1)
    expect(sheet, "a quick flick down left the box open").to_have_count(0)


def test_a_short_drag_springs_the_expanded_message_box_back(phone):
    type_draft(phone, SHORT_DRAFT)
    sheet = open_expanded_input(phone)
    title = sheet_title(sheet)
    top = title.bounding_box()["y"]

    drag_down(phone, title, 80, seconds=0.25)
    try:
        phone.wait_for_function(BACK_IN_PLACE, arg=[title.element_handle(), top], timeout=SETTLE_MS)
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"a short drag left the box moved: its title is at {title.bounding_box()}, was at {top}"
        ) from None
    expect(sheet).to_be_visible()

    sheet.get_by_text(SHORT_DRAFT[-1], exact=True).tap()
    phone.keyboard.press("End")
    phone.keyboard.type(" still typing")
    expect(sheet).to_contain_text(f"{SHORT_DRAFT[-1]} still typing")


def test_a_drag_down_scrolls_a_scrolled_expanded_message_box_back_before_closing_it(phone):
    type_draft(phone, LONG_DRAFT)
    sheet = open_expanded_input(phone)
    first_line = sheet.get_by_text(LONG_DRAFT[0], exact=True)

    swipe(phone, (MARGIN_X, SCREEN["height"] - 100), (MARGIN_X, 150), seconds=0.5)
    expect_off_screen(first_line, "a drag up did not scroll the draft")
    # longer than the drag up, so the draft is back at its top whatever it showed at first
    drag_down(phone, sheet_title(sheet), SCREEN["height"] - 60, seconds=1.2)
    expect_on_screen(first_line, "a drag down on the title did not scroll the draft back up")
    # bounded: a sheet taken along by the drag would close within a fraction of this
    phone.wait_for_timeout(500)
    expect(sheet, "a drag down on the title of a scrolled draft closed the box").to_be_visible()

    drag_down(phone, sheet_title(sheet), SCREEN["height"] / 2, seconds=1.2)
    expect(sheet, "a drag down on the title at the draft's top left the box open").to_have_count(0)


def test_a_long_press_then_a_drag_leaves_the_expanded_message_box_in_place(phone):
    type_draft(phone, SHORT_DRAFT)
    sheet = open_expanded_input(phone)
    title = sheet_title(sheet)
    top = title.bounding_box()["y"]

    # held past the sheet's 200ms long press, short of the browser's own, which selects a word
    drag_down(phone, title, 400, seconds=0.8, hold=0.3)
    # bounded: a sheet taken along by the drag would close within a fraction of this
    phone.wait_for_timeout(500)
    expect(sheet, "a drag after a long press closed the box").to_be_visible()
    moved = title.bounding_box()["y"] - top
    assert abs(moved) < 1, f"a drag after a long press moved the box by {moved}px"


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


# an iPhone keeps this much of the bottom of the screen safe for its home indicator
HOME_BAR = 34
# the indicator line it draws there is 5 pixels tall and 8 above the foot of the screen
INDICATOR_TOP = 8 + 5
# a button clears the line with as much room above it as below it
CLEAR_OF_THE_LINE = INDICATOR_TOP + 8

HEIGHT_ABOVE_THE_FOOT = """async (element) => {
    await new Promise(requestAnimationFrame);
    return window.innerHeight - element.getBoundingClientRect().bottom;
}"""


def set_home_bar(page: Page, height: int) -> None:
    """Give the screen a bottom safe area, as an iPhone without a home button has."""
    session = page.context.new_cdp_session(page)
    try:
        session.send("Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": height}})
    finally:
        session.detach()


def heights_above_the_foot(page: Page, home_bar: int) -> dict[str, float]:
    """How far the send button and the sidebar's user button sit above the foot of the screen."""
    set_home_bar(page, home_bar)
    tap_on_screen(open_sidebar_button(page))
    expect_sidebar_open(page)
    buttons = {"send": send_button(page), "user": user_menu_trigger(page)}
    heights = {name: button.evaluate(HEIGHT_ABOVE_THE_FOOT) for name, button in buttons.items()}
    tap_on_screen(sidebar(page).get_by_role("button", name="Close Sidebar"))
    expect_sidebar_closed(page)
    return heights


def test_the_send_and_user_buttons_keep_clear_of_the_home_bar(phone, upstream):
    """In the app installed on an iPhone the message box and the sidebar's bottom row sat on the
    home indicator (open-webui/open-webui#35409); passes on dev f28453104 and fails on
    c2bbab6cf.
    """
    ask_by_tapping(phone, upstream, f"Is the ferry on time? {uuid.uuid4().hex[:6]}", "It is.")
    chat_input(phone).fill("And tomorrow?")

    without = heights_above_the_foot(phone, 0)
    raised = {name: px for name, px in without.items() if px >= HOME_BAR}
    assert not raised, f"raised as if for a home bar on a screen with none: {raised}"

    on_the_line = {
        name: px
        for name, px in heights_above_the_foot(phone, HOME_BAR).items()
        if px < CLEAR_OF_THE_LINE
    }
    assert not on_the_line, (
        f"on or just above the home indicator line, {INDICATOR_TOP}px above the foot of the"
        f" screen, px above the foot: {on_the_line}"
    )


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
    menu = phone.get_by_role("menu")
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
    tap_on_screen(sidebar(page).get_by_role("button", name="Chat Menu").last)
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
