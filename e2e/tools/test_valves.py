"""Journey: valves set in the browser reach the tool or function the next chat runs.

An admin opens a tool's Valves from the workspace tool list, finds every field on its default,
switches each one to a custom value (text, number, switch, choice list, option list and a
password) and saves; the tool the scripted model calls next returns exactly those values, and
the dialog shows them again after a reload. In the admin Functions tab of Settings a pipe's valves
are saved the same way, and a valve switched back to Default runs with its default again. Users
set their own user valves from a chat, through the knob beside a tool in the Integrations menu
or the Valves section of the chat controls; the tool sees each user's own value, and the
default until a user saves one. A list user valve in the chat controls is saved the way the
valves dialog saves it (open-webui/open-webui#31300, issue #31299): left unset it keeps its
default when another valve is saved, a typed list loses its empty entries and later edits
still save. A nullable valve switched to Custom in the chat controls and emptied again saves
without an error (issue #34475): the panel used to send the empty box, which the server refuses.
That test fails on dev 8b11a2018 at its first check and passes on the fix 0d58d4236; the optional
text and Valves dialog steps after it check that the fix leaves those as they were.

`test_pipe_valves_saved_from_the_function_list_shape_its_next_reply` is red now and then on dev
896056690: since de73bb830 the reply in a new chat sometimes stays blank until a reload although the
server saved it whole (open-webui/open-webui#32091, fixed by 958ad3673).

Discriminates: passes on dev 176d31d1d; in a frontend copy, the valves dialog saving an empty
form turned the tool, pipe, reset and Integrations menu tests red and left the chat controls test
green, while the Default button leaving a custom value in place together with the chat controls
never saving turned only the reset and chat controls tests red. With `be35c8f65` reverted (the
015dbc861 mutation build) both list valve tests go red.

The four tests of user valves set from a chat (the Integrations menu and the chat controls) run
in the main chat and in a side chat. The tests that set valves on the workspace and admin pages
stay on the main chat: the page is what they are about, and the chat only shows their effect.
The side chat variants are green on dev c15f28649 and on head e791cbdde.
"""

from __future__ import annotations

import json
import re
import textwrap
import time
import uuid
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.access import grant
from harness.plugins import installed_function
from utils.admin_areas import FUNCTIONS, function_row, functions, open_functions
from utils.chat_controls import open_chat_controls, open_section
from utils.chat_surface import MAIN_CHAT, ChatSurface
from utils.chat_ui import (
    Chat,
    chat_input,
    close_menu,
    expect_reply,
    integration_row,
    open_integrations_menu,
    send,
)
from utils.menus import late_menu_entry
from utils.valves import customise, valve
from utils.workspace_list import item_row

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def source(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


FRONT_DESK_TOOL = source(
    """
    import json
    from typing import Literal

    from pydantic import BaseModel, Field

    class Tools:
        class Valves(BaseModel):
            greeting: str = Field("hello", description="What the desk says first")
            max_rooms: int = Field(3, description="How many rooms to list")
            include_closed: bool = Field(False, description="List closed rooms too")
            mood: Literal["calm", "cheerful", "stern"] = Field(
                "calm", description="How the desk sounds"
            )
            region: str = Field(
                "eu-west",
                description="Where the rooms are",
                json_schema_extra={"input": {"type": "select", "options": ["eu-west", "us-east"]}},
            )
            api_key: str = Field(
                "",
                description="Key for the booking service",
                json_schema_extra={"input": {"type": "password"}},
            )

        def __init__(self):
            self.valves = self.Valves()

        async def desk_settings(self) -> str:
            \"\"\"Report how the front desk is set up.\"\"\"
            return json.dumps(self.valves.model_dump(), sort_keys=True)
    """
)

NAMING_TOOL = source(
    """
    from pydantic import BaseModel, Field

    class Tools:
        class UserValves(BaseModel):
            nickname: str = Field("guest", description="What the tool calls you")

        async def whoami(self, __user__: dict) -> str:
            \"\"\"Say what the tool calls the user.\"\"\"
            return f"calling you {__user__['valves'].nickname}"
    """
)

BOOKING_TOOL = source(
    """
    import json
    from typing import Optional

    from pydantic import BaseModel, Field

    class Tools:
        class UserValves(BaseModel):
            nickname: str = Field("guest", description="What the tool calls you")
            rooms: list[str] = Field(["lobby"], description="Rooms you may book")
            reminders: Optional[bool] = Field(None, description="Remind you before a booking")
            desk_note: Optional[str] = Field("ring twice", description="A note for the desk")

        async def booking(self, __user__: dict) -> str:
            \"\"\"Say what the user may book.\"\"\"
            valves = __user__["valves"]
            return json.dumps({"nickname": valves.nickname, "rooms": valves.rooms})
    """
)

GREETING_PIPE = source(
    """
    from pydantic import BaseModel, Field

    class Pipe:
        class Valves(BaseModel):
            greeting: str = Field("hello", description="What the pipe says first")
            rooms: int = Field(1, description="How many rooms are free")
            open: bool = Field(False, description="Whether the desk is open")

        def __init__(self):
            self.valves = self.Valves()

        async def pipe(self, body):
            state = "open" if self.valves.open else "closed"
            return f"{self.valves.greeting}, {self.valves.rooms} rooms, {state}"
    """
)


def tool_results(upstream, question: str) -> list[str]:
    answered = [
        request for request in upstream.chat_requests() if reply.answering(question)(request)
    ]
    conversation = reply.conversation(answered[-1])
    # a side chat can hold earlier turns: count from the question's own turn on
    asked = max(number for number, entry in enumerate(conversation) if entry["role"] == "user")
    return [entry["content"] for entry in conversation[asked:] if entry["role"] == "tool"]


def start_fresh(chat: Chat, *, reload: bool = True) -> None:
    """Open the chat page anew; a side chat has no address of its own and stays as it is, with
    whatever menu a step before left open closed."""
    if isinstance(chat, ChatSurface):
        if chat.is_side:
            close_menu(chat)
        elif reload or urlparse(chat.page.url).path != "/" or urlparse(chat.page.url).query:
            chat.page.goto("/")
    elif reload or urlparse(chat.url).path != "/" or urlparse(chat.url).query:
        chat.goto("/")


def have_tool_on(chat: Chat, tool_name: str) -> None:
    """Switch the tool on for the next message unless the chat has it on already."""
    menu = open_integrations_menu(chat)
    menu.get_by_role("menuitem", name=re.compile(r"^Tools")).click()
    tool = menu.get_by_role("menuitemcheckbox", name=tool_name)
    if tool.get_attribute("aria-checked") != "true":
        tool.click()
    expect(tool).to_have_attribute("aria-checked", "true")
    close_menu(chat)


def ask_tool(
    chat: Chat, upstream, tool_name: str, function_name: str, question: str, *, reload: bool = True
) -> None:
    upstream.queue(
        reply.tool_call(function_name, {}, match=reply.answering(question)),
        reply.text(f"answered {question}", match=reply.answering(question)),
    )
    start_fresh(chat, reload=reload)
    have_tool_on(chat, tool_name)
    send(chat, question)
    expect_reply(chat, f"answered {question}")


@pytest.fixture
def desk_admin(make_user):
    """A fresh admin; the tools it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for tool in client.get("/api/v1/tools/").json():
            if tool["user_id"] == account.id:
                client.delete(f"/api/v1/tools/id/{tool['id']}/delete")


def _create_tool(owner, name: str, content: str, access_grants: list[dict] | None = None) -> str:
    tool_id = f"tool_{uuid.uuid4().hex[:8]}"
    with owner.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": name,
                "content": content,
                "meta": {"description": "installed by a regression test"},
                "access_grants": access_grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return tool_id


def open_tool_valves(page: Page, name: str) -> Locator:
    if not page.url.endswith("/workspace/tools"):
        page.goto("/workspace/tools")
    page.get_by_role("textbox", name="Search Tools").fill(name)
    card = item_row(page, name)
    card.get_by_role("button", name="Valves").click()
    return page.get_by_role("dialog").filter(has_text="Valves")


def test_tool_valves_of_every_field_type_are_saved_and_reach_the_tool(
    page_for, desk_admin, upstream
):
    name = f"Front desk {uuid.uuid4().hex[:6]}"
    _create_tool(desk_admin, name, FRONT_DESK_TOOL)
    page = page_for(desk_admin, path="/workspace/tools")
    dialog = open_tool_valves(page, name)
    expect(dialog.get_by_role("button", name="Default")).to_have_count(6)
    expect(dialog.get_by_role("textbox")).to_have_count(0)

    greeting = valve(dialog, "Greeting", "What the desk says first")
    customise(greeting)
    expect(greeting.get_by_role("textbox")).to_have_value("hello")
    greeting.get_by_role("textbox").fill("welcome back")
    max_rooms = valve(dialog, "Max Rooms", "How many rooms to list")
    customise(max_rooms)
    max_rooms.get_by_role("textbox").fill("12")
    include_closed = valve(dialog, "Include Closed", "List closed rooms too")
    customise(include_closed)
    include_closed.get_by_role("switch").click()
    expect(include_closed.get_by_text("Enabled")).to_be_visible()
    mood = valve(dialog, "Mood", "How the desk sounds")
    customise(mood)
    mood.get_by_role("combobox").select_option("stern")
    region = valve(dialog, "Region", "Where the rooms are")
    customise(region)
    region.get_by_role("combobox").select_option("us-east")
    api_key = valve(dialog, "Api Key", "Key for the booking service")
    customise(api_key)
    api_key.get_by_label("Key for the booking service").fill("sk-desk-42")
    dialog.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Valves updated successfully")).to_be_visible()

    question = "how is the desk set up?"
    ask_tool(page, upstream, name, "desk_settings", question)
    saved = {
        "api_key": "sk-desk-42",
        "greeting": "welcome back",
        "include_closed": True,
        "max_rooms": 12,
        "mood": "stern",
        "region": "us-east",
    }
    assert [json.loads(result) for result in tool_results(upstream, question)] == [saved]

    page.reload()
    dialog = open_tool_valves(page, name)
    expect(dialog.get_by_role("button", name="Custom")).to_have_count(6)
    greeting = valve(dialog, "Greeting", "What the desk says first")
    expect(greeting.get_by_role("textbox")).to_have_value("welcome back")
    mood = valve(dialog, "Mood", "How the desk sounds")
    expect(mood.get_by_role("combobox")).to_have_value("stern")


def open_function_valves(settings: Locator, function_id: str) -> Locator:
    """The Valves dialog of `function_id`, opened from its row in the admin Functions tab."""
    settings.get_by_role("textbox", name="Search Functions").fill(function_id)
    function_row(settings, function_id).get_by_role("button", name="Valves").click()
    return settings.page.get_by_role("dialog").filter(has_text="Valves")


def ask_pipe(page: Page, pipe_id: str, question: str, answer: str) -> None:
    target = f"/?models={pipe_id}"
    if not page.url.endswith(target):
        page.goto(target)
    send(page, question)
    expect_reply(page, answer)


def test_pipe_valves_saved_from_the_function_list_shape_its_next_reply(page_for, admin):
    with installed_function(admin, GREETING_PIPE) as pipe_id:
        page = page_for(admin, path=f"/?models={pipe_id}")
        ask_pipe(page, pipe_id, "is the desk open?", "hello, 1 rooms, closed")

        dialog = open_function_valves(open_functions(page), pipe_id)
        greeting = valve(dialog, "Greeting", "What the pipe says first")
        customise(greeting)
        greeting.get_by_role("textbox").fill("good evening")
        rooms = valve(dialog, "Rooms", "How many rooms are free")
        customise(rooms)
        rooms.get_by_role("textbox").fill("4")
        is_open = valve(dialog, "Open", "Whether the desk is open")
        customise(is_open)
        is_open.get_by_role("switch").click()
        dialog.get_by_role("button", name="Save").click()
        expect(page.get_by_text("Valves updated successfully")).to_be_visible()

        ask_pipe(page, pipe_id, "is the desk open now?", "good evening, 4 rooms, open")


def test_a_valve_switched_back_to_default_runs_with_its_default(page_for, admin):
    with installed_function(admin, GREETING_PIPE) as pipe_id:
        with admin.client() as client:
            saved = client.post(
                f"/api/v1/functions/id/{pipe_id}/valves/update",
                json={"greeting": "good evening", "rooms": 4},
            )
        assert saved.status_code == 200, saved.text
        page = page_for(admin, path=FUNCTIONS)
        dialog = open_function_valves(functions(page), pipe_id)
        greeting = valve(dialog, "Greeting", "What the pipe says first")
        greeting.get_by_role("button", name="Custom").click()
        expect(greeting.get_by_role("button", name="Default")).to_be_visible()
        expect(greeting.get_by_role("textbox")).to_have_count(0)
        dialog.get_by_role("button", name="Save").click()
        expect(page.get_by_text("Valves updated successfully")).to_be_visible()

        ask_pipe(page, pipe_id, "who greets me?", "hello, 4 rooms, closed")


@pytest.fixture
def naming_tool(admin, make_user):
    """A tool with a user valve, shared for reading with two fresh users."""
    first, second = make_user(), make_user()
    name = f"Name tag {uuid.uuid4().hex[:6]}"
    grants = [grant("user", first.id, "read"), grant("user", second.id, "read")]
    tool_id = _create_tool(admin, name, NAMING_TOOL, grants)
    yield name, tool_id, first, second
    with admin.client() as client:
        client.delete(f"/api/v1/tools/id/{tool_id}/delete")


def set_nickname_from_integrations(chat: Chat, tool_name: str, nickname: str) -> None:
    start_fresh(chat, reload=False)
    expect(chat_input(chat)).to_be_visible()
    open_integrations_menu(chat)
    chat.page.get_by_role("menuitem", name=re.compile(r"^Tools")).click()
    tool_row = integration_row(chat.page.get_by_role("menu"), tool_name)
    tool_row.hover()
    late_menu_entry(tool_row, "Valves").click()
    dialog = chat.page.get_by_role("dialog").filter(has_text="Valves")
    nickname_valve = valve(dialog, "Nickname", "What the tool calls you")
    customise(nickname_valve)
    nickname_valve.get_by_role("textbox").fill(nickname)
    dialog.get_by_role("button", name="Save").click()
    expect(chat.page.get_by_text("Valves updated successfully")).to_be_visible()


def test_each_user_sets_their_own_user_valves_from_the_integrations_menu(
    chat_for, naming_tool, upstream
):
    name, _, first, second = naming_tool
    first_chat, second_chat = chat_for(first), chat_for(second)
    set_nickname_from_integrations(first_chat, name, "Captain")
    set_nickname_from_integrations(second_chat, name, "Doc")

    ask_tool(first_chat, upstream, name, "whoami", "what do you call me?")
    ask_tool(second_chat, upstream, name, "whoami", "which name is mine?")

    assert tool_results(upstream, "what do you call me?") == ["calling you Captain"]
    assert tool_results(upstream, "which name is mine?") == ["calling you Doc"]


def open_chat_controls_valves(chat: Chat, tool_name: str) -> Locator:
    panel = open_section(open_chat_controls(chat), "Valves")
    tool_picker = chat.page.get_by_role("combobox").filter(
        has=chat.page.get_by_role("option", name=tool_name)
    )
    tool_picker.select_option(label=tool_name)
    return panel.locator("form").filter(has=tool_picker)


def test_user_valves_set_in_the_chat_controls_replace_the_default(chat_for, naming_tool, upstream):
    name, tool_id, first, _ = naming_tool
    chat = chat_for(first)
    ask_tool(chat, upstream, name, "whoami", "who am I to you?", reload=False)

    panel = open_chat_controls_valves(chat, name)
    nickname_valve = valve(panel, "Nickname", "What the tool calls you")
    customise(nickname_valve)
    # switching to Custom saves the default and puts it back with this notice
    expect(chat.page.get_by_text("Valves updated", exact=True)).to_be_visible()
    nickname_valve.get_by_role("textbox").fill("Skipper")
    nickname_valve.get_by_role("textbox").press("Tab")
    saved = saved_user_valves(first, tool_id, {"nickname": "Skipper"})
    assert saved == {"nickname": "Skipper"}, f"the typed nickname was not saved: {saved}"

    ask_tool(chat, upstream, name, "whoami", "who am I to you now?")
    assert tool_results(upstream, "who am I to you?") == ["calling you guest"]
    assert tool_results(upstream, "who am I to you now?") == ["calling you Skipper"]


@pytest.fixture
def booking_tool(admin, make_user):
    """A tool with a text, a list, a nullable on/off and a nullable text user valve, shared for
    reading with a fresh user."""
    booker = make_user()
    name = f"Booking {uuid.uuid4().hex[:6]}"
    tool_id = _create_tool(admin, name, BOOKING_TOOL, [grant("user", booker.id, "read")])
    yield name, tool_id, booker
    with admin.client() as client:
        client.delete(f"/api/v1/tools/id/{tool_id}/delete")


def booking_result(upstream, question: str) -> dict:
    return json.loads(tool_results(upstream, question)[0])


def type_into(row: Locator, text: str) -> None:
    # the panel saves a moment after a field changes
    row.get_by_role("textbox").fill(text)
    row.get_by_role("textbox").press("Tab")


def saved_user_valves(account, tool_id: str, expected: dict) -> dict:
    """The account's stored user valves, polled until they read `expected` or 10 seconds pass."""
    deadline = time.monotonic() + 10
    while True:
        with account.client() as client:
            saved = client.get(f"/api/v1/tools/id/{tool_id}/valves/user").json()
        if saved == expected or time.monotonic() > deadline:
            return saved
        time.sleep(0.2)


def test_an_unset_list_valve_keeps_its_default_when_the_chat_controls_save_another(
    chat_for, booking_tool, upstream
):
    name, tool_id, booker = booking_tool
    chat = chat_for(booker)
    ask_tool(chat, upstream, name, "booking", "what may I book?", reload=False)

    panel = open_chat_controls_valves(chat, name)
    rooms_valve = valve(panel, "Rooms", "Rooms you may book")
    expect(
        late_menu_entry(rooms_valve, "Default"), "the unset list shows as Custom (#31300)"
    ).to_be_visible()
    nickname_valve = valve(panel, "Nickname", "What the tool calls you")
    customise(nickname_valve)
    type_into(nickname_valve, "Skipper")
    expect(chat.page.get_by_text("Valves updated", exact=True)).to_be_visible()

    ask_tool(chat, upstream, name, "booking", "what may I book now?")
    assert booking_result(upstream, "what may I book now?") == {
        "nickname": "Skipper",
        "rooms": ["lobby"],
    }, "saving another valve replaced the list's default (#31300)"


def test_a_list_valve_set_in_the_chat_controls_drops_empty_entries_and_keeps_saving(
    chat_for, booking_tool, upstream
):
    name, tool_id, booker = booking_tool
    with booker.client() as client:
        seeded = client.post(
            f"/api/v1/tools/id/{tool_id}/valves/user/update", json={"rooms": ["lobby", "hall"]}
        )
    assert seeded.status_code == 200, seeded.text
    chat = chat_for(booker)
    ask_tool(chat, upstream, name, "booking", "which rooms are mine?", reload=False)

    panel = open_chat_controls_valves(chat, name)
    rooms_valve = valve(panel, "Rooms", "Rooms you may book")
    expect(rooms_valve.get_by_role("textbox")).to_have_value("lobby,hall")
    type_into(rooms_valve, "north, south, ")
    # the panel takes the saved valves back with this notice; an edit before it would be replaced
    expect(chat.page.get_by_text("Valves updated", exact=True)).to_be_visible()
    nickname_valve = valve(panel, "Nickname", "What the tool calls you")
    customise(nickname_valve)
    type_into(nickname_valve, "Skipper")

    expected = {"nickname": "Skipper", "rooms": ["north", "south"]}
    saved = saved_user_valves(booker, tool_id, expected)
    assert saved == expected, f"the list or a later edit was saved wrongly (#31300): {saved}"
    ask_tool(chat, upstream, name, "booking", "which rooms are mine now?")
    assert booking_result(upstream, "which rooms are mine now?") == expected


@pytest.mark.chat_surfaces(MAIN_CHAT)
def test_a_nullable_valve_switched_to_custom_and_emptied_again_saves_without_an_error(
    chat_for, booking_tool
):
    name, tool_id, booker = booking_tool
    chat = chat_for(booker)
    page = chat.page
    refused = page.get_by_text("Error updating tool user valves")

    panel = open_chat_controls_valves(chat, name)
    reminders_valve = valve(panel, "Reminders", "Remind you before a booking")
    customise(reminders_valve)
    expect(reminders_valve.get_by_role("textbox")).to_have_value("")
    # the panel saves half a second after a change; give a save of the blank time to fail
    page.wait_for_timeout(2000)
    assert refused.count() == 0, "switching to Custom sent a blank the server refused (#34475)"
    type_into(reminders_valve, "true")
    expect(page.get_by_text("Valves updated", exact=True)).to_be_visible()
    saved = saved_user_valves(booker, tool_id, {"reminders": True})
    assert saved == {"reminders": True}, f"the typed value was saved wrongly (#34475): {saved}"

    type_into(reminders_valve, "")
    expect(late_menu_entry(reminders_valve, "Default")).to_be_visible()
    assert refused.count() == 0, "emptying the box sent a blank the server refused (#34475)"
    saved = saved_user_valves(booker, tool_id, {})
    assert saved == {}, f"the emptied valve did not go back to its default (#34475): {saved}"

    # an optional text keeps an emptied box as an empty text
    note_valve = valve(panel, "Desk Note", "A note for the desk")
    notices = page.get_by_text("Valves updated", exact=True)
    expect(notices).to_have_count(0)
    customise(note_valve)
    expect(note_valve.get_by_role("textbox")).to_have_value("ring twice")
    # Custom saves the default and takes it back with this notice; an earlier edit would be replaced
    expect(notices).to_be_visible()
    type_into(note_valve, "")
    saved = saved_user_valves(booker, tool_id, {"desk_note": ""})
    assert saved == {"desk_note": ""}, f"the emptied optional text was not kept: {saved}"

    # the Valves dialog asks for a value before it saves a blank one
    start_fresh(chat)
    open_integrations_menu(chat)
    page.get_by_role("menuitem", name=re.compile(r"^Tools")).click()
    tool_row = integration_row(page.get_by_role("menu"), name)
    tool_row.hover()
    late_menu_entry(tool_row, "Valves").click()
    dialog = page.get_by_role("dialog").filter(has_text="Valves")
    dialog_reminders = valve(dialog, "Reminders", "Remind you before a booking")
    customise(dialog_reminders)
    dialog.get_by_role("button", name="Save").click()
    # a save of the blank would answer within this time
    page.wait_for_timeout(1000)
    assert refused.count() == 0, "the Valves dialog sent a blank the server refused"
    saved = saved_user_valves(booker, tool_id, {"desk_note": ""})
    assert saved == {"desk_note": ""}, f"the Valves dialog changed the saved valves: {saved}"
