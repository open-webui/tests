"""Journey: actions as buttons under a reply, and what pressing one does.

A global action shows its button under a reply on any model; pressing it rewrites the reply, as
the action docs promise for an action that returns `{"messages": [...]}`. An action that asks the
person something opens a dialog with its title and message: Cancel tells the action nobody
answered, and a typed answer reaches it, also when the action ran a script in the page while the
dialog was open (open-webui/open-webui#32744, fix 2d9852c60). An action with sub-actions shows
one button per sub-action, each running its own branch, and the buttons are ordered by each
action's `priority` valve, so raising one in its Valves dialog moves its buttons to the end. An
action switched off in the admin Functions tab of Settings leaves the reply.

A confirmation longer than a phone's screen scrolls inside its dialog, so its Confirm button can be
reached and the action goes ahead. The dialog had no scrolling of its own and the page behind it
is locked, so on a 375 by 667 screen Confirm and Cancel sat below the screen with no way to reach
them (open-webui/open-webui#35414, fixed on fix/confirm-dialog-scroll 7b0bcad99). That test runs
in the main chat only, as the dialog is the same beside a side chat.

The other tests run in the main chat and a side chat (`utils/chat_surface.py`). A side chat reply
had none of the action buttons (open-webui/open-webui#34014, fix PR open-webui/open-webui#34064):
the side chat variants are red on dev c15f28649.

The rewrite test is red on dev: the action's new content is stored on the reply, but the page
renders a reply from its `output` items, which the rewrite leaves alone, so the old text stays on
screen live and after a reload (open-webui/open-webui#32023, fixed by 200036f6a).

Discriminates: on dev ebc6add67 all pass but the rewrite test (the bug above), which passes on a
frontend build that writes the action's content into the reply's output as well. One backend copy
whose action route hands the action no event caller, whose model list orders actions by id alone
and whose active function lookup ignores the switch turned the dialog, priority and switch tests
red, each on its own edit. The script test goes red on the 0.12.4 pre-fix build (2d9852c60
reverted among other fixes): the typed answer goes to the script's call and never reaches the
action. The long confirmation test passes on the 7b0bcad99 build and is red on the dev build
4085102d2: Confirm only comes on the screen by scrolling the locked box behind the dialog.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.plugins import installed_function
from utils.admin_areas import FUNCTIONS, function_row, functions
from utils.chat_surface import ChatSurface
from utils.chat_ui import expect_reply, last_reply, send, start_from_link
from utils.phone import PHONE, expect_reachable, send_by_tapping, tap_on_screen
from utils.valves import customise, valve

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

FAIR_COPY_ACTION = """class Action:
    async def action(self, body: dict):
        pressed = body["messages"][-1]
        return {"messages": [{"id": body["id"], "content": "Fair copy: " + pressed["content"]}]}
"""

BOARDING_ACTION = """class Action:
    async def action(self, body: dict, __event_call__=None, __event_emitter__=None):
        answer = await __event_call__(
            {
                "type": "input",
                "data": {
                    "title": "Who is boarding?",
                    "message": "Name the passenger for the pass.",
                    "placeholder": "Passenger name",
                },
            }
        )
        note = f"Boarding pass printed for {answer}" if answer else "Boarding cancelled"
        await __event_emitter__({"type": "notification", "data": {"type": "info", "content": note}})
"""

# The dialog opens from a task; the first script returns once the page shows it, so the second
# script reaches the page while the dialog is open.
SCRIPTED_BOARDING_ACTION = """import asyncio

DIALOG_SHOWN = '''
await new Promise((resolve) => {
    const check = () =>
        document.querySelector('[role=dialog]')?.textContent.includes('Who is boarding?')
            ? resolve()
            : setTimeout(check, 50);
    check();
});
return true;
'''


class Action:
    async def action(self, body: dict, __event_call__=None, __event_emitter__=None):
        asking = asyncio.create_task(
            __event_call__(
                {
                    "type": "input",
                    "data": {
                        "title": "Who is boarding?",
                        "message": "Name the passenger for the pass.",
                        "placeholder": "Passenger name",
                    },
                }
            )
        )
        await __event_call__({"type": "execute", "data": {"code": DIALOG_SHOWN}})
        await __event_call__({"type": "execute", "data": {"code": "return document.title;"}})
        answer = await asking
        note = f"Boarding pass printed for {answer}" if answer else "Boarding cancelled"
        await __event_emitter__({"type": "notification", "data": {"type": "info", "content": note}})
"""

STAMPING_ACTION = """from pydantic import BaseModel, Field


class Action:
    actions = [
        {"id": "arrival", "name": "Stamp arrival"},
        {"id": "departure", "name": "Stamp departure"},
    ]

    class Valves(BaseModel):
        priority: int = Field(1, description="Lower shows first")

    def __init__(self):
        self.valves = self.Valves()

    async def action(self, body: dict, __id__=None, __event_emitter__=None):
        note = {"type": "success", "content": f"Stamped {__id__}"}
        await __event_emitter__({"type": "notification", "data": note})
"""

FERRY_TERMS_ACTION = """TERMS = "\\n\\n".join(
    f"Term {number}: the ferry may leave early in a storm, and a missed sailing is not refunded."
    for number in range(1, 41)
)


class Action:
    async def action(self, body: dict, __event_call__=None, __event_emitter__=None):
        agreed = await __event_call__(
            {"type": "confirmation", "data": {"title": "Accept the ferry terms?", "message": TERMS}}
        )
        note = "Ferry ticket booked" if agreed else "Booking cancelled"
        await __event_emitter__({"type": "notification", "data": {"type": "info", "content": note}})
"""

# a small phone, where the forty terms run far past the foot of the screen
SMALL_PHONE = {**PHONE, "viewport": {"width": 375, "height": 667}}

LOGGING_ACTION = """from pydantic import BaseModel, Field


class Action:
    class Valves(BaseModel):
        priority: int = Field(2, description="Lower shows first")

    def __init__(self):
        self.valves = self.Valves()

    async def action(self, body: dict, __event_emitter__=None):
        note = {"type": "success", "content": "Logged at the desk"}
        await __event_emitter__({"type": "notification", "data": note})
"""


def answered_page(chat: ChatSurface, upstream, question: str, answer: str) -> None:
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    start_from_link(chat, "/")
    send(chat, question)
    expect_reply(chat, answer)


def last_message(chat: ChatSurface) -> Locator:
    """The last reply with the buttons under it."""
    return last_reply(chat).locator("xpath=ancestor::div[starts-with(@id, 'message-')][1]")


def action_button(chat: ChatSurface, name: str) -> Locator:
    return last_message(chat).get_by_role("button", name=name, exact=True)


def function_card(page: Page, kind: str, function_id: str) -> Locator:
    """The row of `function_id` in the admin Functions tab, showing it as a `kind`."""
    settings = functions(page)
    settings.get_by_role("textbox", name="Search Functions").fill(function_id)
    card = function_row(settings, function_id).filter(has_text=kind)
    expect(card).to_be_visible()
    return card


def test_a_global_action_rewrites_the_reply_it_was_pressed_on(
    page_for, chat_for, admin, make_user, upstream
):
    """In a side chat: open-webui/open-webui#34014."""
    with installed_function(admin, FAIR_COPY_ACTION, is_global=True) as action_id:
        chat = chat_for(make_user())
        page = chat.page
        answered_page(chat, upstream, "when does the ferry leave?", "The ferry leaves at noon.")

        with page.expect_response(lambda response: "/api/chat/actions/" in response.url) as ran:
            action_button(chat, action_id).click()
        [rewrite] = ran.value.json()["messages"]
        assert rewrite["content"] == "Fair copy: The ferry leaves at noon."

        shown = (
            "the page keeps showing the reply's output, not the action's rewrite "
            "(open-webui/open-webui#32023)"
        )
        expect(last_reply(chat), shown).to_contain_text("Fair copy: The ferry leaves at noon.")
        chat = chat.reload()
        expect(last_reply(chat), shown).to_contain_text("Fair copy: The ferry leaves at noon.")


def test_an_action_asks_the_person_and_gets_their_answer_or_their_cancel(
    page_for, chat_for, admin, make_user, upstream
):
    """In a side chat: open-webui/open-webui#34014."""
    with installed_function(admin, BOARDING_ACTION, is_global=True) as action_id:
        chat = chat_for(make_user())
        page = chat.page
        answered_page(chat, upstream, "may I board?", "Boarding opens now.")

        action_button(chat, action_id).click()
        dialog = page.get_by_role("dialog", name="Who is boarding?")
        expect(dialog).to_contain_text("Name the passenger for the pass.")
        dialog.get_by_role("button", name="Cancel").click()
        expect(page.get_by_text("Boarding cancelled")).to_be_visible()

        action_button(chat, action_id).click()
        dialog.get_by_placeholder("Passenger name").fill("Ada Lovelace")
        dialog.get_by_role("button", name="Confirm").click()
        expect(page.get_by_text("Boarding pass printed for Ada Lovelace")).to_be_visible()


def test_an_answer_reaches_the_action_after_it_ran_a_script_in_the_page(
    page_for, chat_for, admin, make_user, upstream
):
    """open-webui/open-webui#32744, fix 2d9852c60: the answer went to the script's call instead.

    In a side chat: open-webui/open-webui#34014."""
    with installed_function(admin, SCRIPTED_BOARDING_ACTION, is_global=True) as action_id:
        chat = chat_for(make_user())
        page = chat.page
        answered_page(chat, upstream, "may I board after a script?", "Boarding opens now.")

        action_button(chat, action_id).click()
        dialog = page.get_by_role("dialog", name="Who is boarding?")
        dialog.get_by_placeholder("Passenger name").fill("Grace Hopper")
        dialog.get_by_role("button", name="Confirm").click()
        expect(page.get_by_text("Boarding pass printed for Grace Hopper")).to_be_visible()

        action_button(chat, action_id).click()
        dialog.get_by_role("button", name="Cancel").click()
        expect(page.get_by_text("Boarding cancelled")).to_be_visible()


def test_a_confirmation_longer_than_a_phone_screen_scrolls_to_its_buttons(
    page_for, admin, make_user, upstream
):
    """open-webui/open-webui#35414: Confirm sat below the screen with no way to scroll to it."""
    with installed_function(admin, FERRY_TERMS_ACTION, is_global=True) as action_id:
        page = page_for(make_user(), **SMALL_PHONE)
        upstream.queue(
            reply.text("Tickets are on sale.", match=reply.answering("can I book the ferry?"))
        )
        # Enter on a phone's keyboard starts a new line, so the message goes with the send button
        send_by_tapping(page, "can I book the ferry?")
        expect_reply(page, "Tickets are on sale.")

        tap_on_screen(action_button(page, action_id))
        dialog = page.get_by_role("dialog", name="Accept the ferry terms?")
        expect(dialog).to_contain_text("Term 40: the ferry may leave early")
        confirm = dialog.get_by_role("button", name="Confirm")
        expect_reachable(confirm)
        confirm.tap()
        expect(page.get_by_text("Ferry ticket booked")).to_be_visible()


def action_order(chat: ChatSurface, names: list[str]) -> list[str]:
    """The reply's buttons among `names`, left to right."""
    labels = (
        last_message(chat)
        .get_by_role("button")
        .evaluate_all("(buttons) => buttons.map((button) => button.getAttribute('aria-label'))")
    )
    return [label for label in labels if label in names]


def test_sub_actions_each_run_and_follow_their_priority_valve(
    page_for, chat_for, admin, make_user, upstream
):
    """In a side chat: open-webui/open-webui#34014."""
    with (
        installed_function(admin, STAMPING_ACTION, is_global=True) as stamping_id,
        installed_function(admin, LOGGING_ACTION, is_global=True) as logging_id,
    ):
        names = ["Stamp arrival", "Stamp departure", logging_id]
        chat = chat_for(make_user())
        page = chat.page
        answered_page(chat, upstream, "may I land here?", "Welcome ashore.")
        expect(action_button(chat, logging_id)).to_be_visible()
        assert action_order(chat, names) == names

        action_button(chat, "Stamp departure").click()
        expect(page.get_by_text("Stamped departure")).to_be_visible()
        action_button(chat, "Stamp arrival").click()
        expect(page.get_by_text("Stamped arrival")).to_be_visible()

        admin_page = page_for(admin, path=FUNCTIONS)
        function_card(admin_page, "action", stamping_id).get_by_role(
            "button", name="Valves"
        ).click()
        dialog = admin_page.get_by_role("dialog").filter(has_text="Valves")
        priority = valve(dialog, "Priority", "Lower shows first")
        customise(priority)
        priority.get_by_role("textbox").fill("3")
        dialog.get_by_role("button", name="Save").click()
        expect(admin_page.get_by_text("Valves updated successfully")).to_be_visible()

        chat = chat.reload()
        expect(action_button(chat, logging_id)).to_be_visible()
        assert action_order(chat, names) == [logging_id, "Stamp arrival", "Stamp departure"]


def test_an_action_switched_off_leaves_the_reply(page_for, chat_for, admin, make_user, upstream):
    """In a side chat: open-webui/open-webui#34014."""
    with installed_function(admin, LOGGING_ACTION, is_global=True) as action_id:
        chat = chat_for(make_user())
        answered_page(chat, upstream, "where do I check in?", "At the harbour desk.")
        expect(action_button(chat, action_id)).to_be_visible()

        admin_page = page_for(admin, path=FUNCTIONS)
        switch = function_card(admin_page, "action", action_id).get_by_role("switch")
        switch.click()
        expect(switch).not_to_be_checked()

        chat = chat.reload()
        expect_reply(chat, "At the harbour desk.")
        expect(last_message(chat).get_by_role("button", name="Copy")).to_have_count(1)
        expect(action_button(chat, action_id)).to_have_count(0)
