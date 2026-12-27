"""Journey: picking a model's controls in the chat input, and what the provider is sent.

An admin gives a model controls, each a set of approved options that send parameters. The chat
input of a chat on that model shows a Model controls button; its menu lists each control with the
option in use, and a submenu offers Default (naming the default option) and every option. A pick
is saved to the account's settings at once, so it is sent with the next message, kept after a
reload and in later chats, and only for the model it was made on: in a chat with two models the
menu groups the controls by model and each model is sent its own pick, and a model without
controls offers only the chat's own Controls, open, in that menu. On a phone a control's options
open in place of the list, with a way back, and the Chat Variables button beside it still opens
its own form. The picked option's parameters go out alongside what the chat's own Controls (the
last entry of the same menu) set. A user without the Chat Controls or Advanced Params permission
still picks, keeps and sends the controls, while the permission still hides the Controls or their
Advanced Params.

Four red tests pin picks the user can no longer see or clear. Saving Settings > Profile (General
before 3572930d3, which moved the account's parameters there) throws every pick away
(open-webui/open-webui#31997, fixed by 1be0d3412). A pick of a control the admin later removed fails
every message on that model ("Model control thinking: the selected option is no longer available."),
and the menu no longer lists the control to reset it (open-webui/open-webui#31996, fixed by
aaea99005). A pick made before the admin withdrew Chat Controls or Advanced Params gets every
message to any model refused ("You cannot change model parameters."): the button is gone and the
server drops the account's parameter settings, so the pick cannot be cleared
(open-webui/open-webui#31995, fixed by 9b3d599c7).

Every test but the phone one runs in the main chat and in a side chat (`utils/chat_surface.py`),
which picks its models in its own selector in place of a link. The phone test stays on the page: it
is about the phone layout. On dev c15f28649 five of the side variants are red because a side chat
sends none of the account's model control picks, one because its model selector has no Compare for
a second model (no issue filed for either) and the Chat Variables one for
open-webui/open-webui#34020; all pass with the fix PR open-webui/open-webui#34064.

Discriminates: passes on the dev ebc6add67 build except the four red tests. In a frontend build
whose chat sends no picks, whose menu shows for every model and to every account and whose
submenu drops the description, every test fails but the default, other account and Chat Variables
tests; in a backend copy that never merges the picks, every test that reads the request fails;
in a frontend build without the Chat Variables button and whose pick is never saved to the
account, the Chat Variables, reload and new chat, and model switching tests fail.
Retargeted for db5b87494 (#32860), which shows the controls to everyone who can use the model:
passes on dev a915df8ce. The permissions test fails on a build with its button check back (no
button), in a backend copy with its chat route check back (the default is sent) and in one with
its settings check back (the pick is gone after the reload).
Retargeted for 2d7cf5ec9, which moved the chat's Controls into this menu, so a model without
controls shows the button too: passes on dev 3bd0cdd0f.
Retargeted for 187d2ed3e, whose Advanced Params add a Temperature from the Add parameter list.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.model_controls import LENGTH, THINKING, pick, preset_with_controls
from harness.upstream import MOCK_MODEL_ID
from utils.chat_controls import (
    control_button,
    controls_entry,
    model_control_row,
    open_chat_controls,
    open_section,
)
from utils.chat_surface import ChatSurface
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    chat_scope,
    close_menu,
    expect_reply,
    replies,
    send,
    start_another_chat,
    start_from_link,
)
from utils.menus import late_menu_entry
from utils.model_params import set_number
from utils.user_menu import open_settings

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CONTROLS_BUTTON = "Model controls"


def _open_chat(chat: ChatSurface, *model_ids: str) -> None:
    start_from_link(chat, f"/?models={','.join(model_ids)}")
    expect(chat_input(chat)).to_be_visible()


def _open_another_chat(chat: ChatSurface, *model_ids: str) -> ChatSurface:
    chat = start_another_chat(chat, f"/?models={','.join(model_ids)}")
    expect(chat_input(chat)).to_be_visible()
    return chat


def _page_of(chat: Page | ChatSurface) -> Page:
    return chat.page if isinstance(chat, ChatSurface) else chat


def _controls_button(chat: Page | ChatSurface) -> Locator:
    return chat_scope(chat).get_by_label(CONTROLS_BUTTON, exact=True)


def _open_menu(chat: Page | ChatSurface) -> Locator:
    _controls_button(chat).click()
    menu = _page_of(chat).get_by_role("menu").first
    expect(menu).to_be_visible()
    return menu


def _control_row(chat: Page | ChatSurface, label: str) -> Locator:
    return model_control_row(_page_of(chat), label)


def _choices(chat: ChatSurface, control_label: str) -> Locator:
    """Open the submenu of `control_label` in the open menu; its option rows."""
    _control_row(chat, control_label).click()
    options = chat.page.get_by_role("menuitemradio")
    expect(options.first).to_be_visible()
    return options


def _choose(chat: ChatSurface, control_label: str, option_label: str, row: int = 0) -> None:
    """Pick `option_label` of the `row`-th control named `control_label`, and wait for the save."""
    page = chat.page
    _open_menu(chat)
    _control_row(chat, control_label).nth(row).click()
    option = page.get_by_role("menuitemradio", name=option_label, exact=True)
    with page.expect_response(re.compile(r"/api/v1/users/user/settings/update")) as saved:
        option.click()
    assert saved.value.ok, saved.value.text()
    expect(option).to_have_attribute("aria-checked", "true")
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")


def _ask(chat: Page | ChatSurface, upstream, answer: str = "Sure.") -> dict:
    question = f"what does the tide do tonight? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send(chat, question)
    expect_reply(chat, answer)
    return next(filter(reply.answering(question), upstream.chat_requests()))


@pytest.fixture
def tuned(admin):
    with preset_with_controls(admin, {"thinking": THINKING, "length": LENGTH}) as model:
        yield model


# --------------------------------------------------------------------------- the menu


def test_the_menu_lists_each_control_with_the_option_in_use(chat_for, make_user, tuned):
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])

    _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking Medium")
    expect(_control_row(chat, "Answer length")).to_have_accessible_name("Answer length Default")

    options = _choices(chat, "Thinking")
    expect(chat.page.get_by_text(THINKING["description"])).to_be_visible()
    expect(options).to_have_text(["Default · Medium", "Low", "Medium", "High"])
    expect(options.first).to_have_attribute("aria-checked", "true")


def test_a_model_without_controls_offers_only_the_chats_own(chat_for, make_user, tuned):
    chat = chat_for(make_user())
    _open_chat(chat, MOCK_MODEL_ID)
    menu = _open_menu(chat)
    expect(control_button(menu, "Controls")).to_have_attribute("aria-expanded", "true")
    expect(_control_row(chat, "Thinking")).to_have_count(0)
    close_menu(chat)

    _open_chat(chat, tuned["id"])
    menu = _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_be_visible()
    expect(control_button(menu, "Controls")).to_have_attribute("aria-expanded", "false")


def test_chat_variables_and_model_controls_each_open_their_own(chat_for, make_user, admin):
    """In a side chat: open-webui/open-webui#34020 (the Chat Variables button does nothing)."""
    system = (
        'You write for {{chat.variables.audience | text:placeholder="Audience":default="crew"}}.'
    )
    with preset_with_controls(admin, {"thinking": THINKING}, params={"system": system}) as model:
        chat = chat_for(make_user())
        _open_chat(chat, model["id"])

        chat_scope(chat).get_by_role("button", name="Chat Variables").click()
        variables = chat.page.get_by_role("dialog").filter(has_text="Chat Variables")
        expect(variables.get_by_placeholder("Audience")).to_be_visible()
        chat.page.keyboard.press("Escape")
        expect(variables).to_be_hidden()

        _open_menu(chat)
        expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking Medium")


# --------------------------------------------------------------------------- what is sent


def test_the_default_option_is_sent_until_the_user_picks(chat_for, make_user, tuned, upstream):
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])

    sent = _ask(chat, upstream)

    assert sent.get("reasoning_effort") == "medium"
    assert "verbosity" not in sent and "max_tokens" not in sent


def test_a_pick_on_the_new_chat_screen_is_sent_and_kept(chat_for, make_user, tuned, upstream):
    """In a side chat on dev: no pick is sent (no issue filed; fix open-webui/open-webui#34064)."""
    account = make_user()
    chat = chat_for(account)
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "High")
    _choose(chat, "Answer length", "Thorough")

    first = _ask(chat, upstream)
    assert (first.get("reasoning_effort"), first.get("max_tokens")) == ("high", 4096)
    assert (first.get("verbosity"), first.get("text")) == ("high", {"format": {"type": "text"}})

    expect(chat.page).to_have_url(re.compile(r"/c/"))
    chat = chat.reload()
    expect_reply(chat, "Sure.")
    _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking High")
    chat.page.keyboard.press("Escape")
    after_reload = _ask(chat, upstream, "Again.")
    assert after_reload.get("reasoning_effort") == "high"

    _open_chat(chat, tuned["id"])
    in_a_new_chat = _ask(chat, upstream)
    assert in_a_new_chat.get("reasoning_effort") == "high"
    with account.client() as client:
        stored = client.get("/api/v1/users/user/settings").json()
    picks = {"thinking": "high", "length": "thorough"}
    assert stored["ui"]["params"]["model_controls"] == {tuned["id"]: picks}


def test_a_new_pick_mid_chat_applies_from_the_next_message(chat_for, make_user, tuned, upstream):
    """In a side chat on dev: no pick is sent (no issue filed; fix open-webui/open-webui#34064)."""
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])
    assert _ask(chat, upstream, "One.").get("reasoning_effort") == "medium"

    _choose(chat, "Thinking", "Low")
    assert _ask(chat, upstream, "Two.").get("reasoning_effort") == "low"

    _choose(chat, "Thinking", "Default · Medium")
    assert _ask(chat, upstream, "Three.").get("reasoning_effort") == "medium"


def test_another_accounts_picks_are_its_own(chat_for, make_user, tuned, upstream):
    picker = make_user()
    pick(picker, {tuned["id"]: {"thinking": "low"}})
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])

    _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking Medium")
    chat.page.keyboard.press("Escape")
    assert _ask(chat, upstream).get("reasoning_effort") == "medium"


def test_the_chats_own_controls_are_sent_with_the_pick(chat_for, make_user, tuned, upstream):
    """In a side chat on dev: no pick is sent (no issue filed; fix open-webui/open-webui#34064)."""
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "Low")
    panel = open_section(open_chat_controls(chat), "Advanced Params")
    set_number(panel, "Temperature", "0.3")
    close_menu(chat)

    sent = _ask(chat, upstream)

    assert (sent.get("reasoning_effort"), sent.get("temperature")) == ("low", 0.3)


def test_on_a_phone_the_options_open_in_place_with_a_way_back(page_for, make_user, tuned, upstream):
    page = page_for(
        make_user(), path=f"/?models={tuned['id']}", viewport={"width": 400, "height": 800}
    )
    expect(chat_input(page)).to_be_visible()
    _open_menu(page)

    _control_row(page, "Thinking").click()
    expect(_control_row(page, "Answer length")).to_have_count(0)
    with page.expect_response(re.compile(r"/api/v1/users/user/settings/update")):
        page.get_by_role("menuitemradio", name="Low", exact=True).click()
    late_menu_entry(page, "Back: Thinking", exact=True).click()
    expect(_control_row(page, "Thinking")).to_have_accessible_name("Thinking Low")
    expect(_control_row(page, "Answer length")).to_have_accessible_name("Answer length Default")
    page.keyboard.press("Escape")

    assert _ask(page, upstream).get("reasoning_effort") == "low"


# --------------------------------------------------------------------------- several models


def test_each_model_keeps_its_own_pick_when_switching(chat_for, make_user, admin, upstream):
    """In a side chat on dev: no pick is sent (no issue filed; fix open-webui/open-webui#34064)."""
    with (
        preset_with_controls(admin, {"thinking": THINKING}, name="Harbour pilot") as pilot,
        preset_with_controls(admin, {"thinking": THINKING}, name="Lighthouse keeper") as keeper,
    ):
        chat = chat_for(make_user())
        _open_chat(chat, pilot["id"])
        _choose(chat, "Thinking", "High")
        assert _ask(chat, upstream, "Pilot.").get("reasoning_effort") == "high"

        chat = _open_another_chat(chat, keeper["id"])
        _open_menu(chat)
        expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking Medium")
        chat.page.keyboard.press("Escape")
        assert _ask(chat, upstream, "Keeper.").get("reasoning_effort") == "medium"

        chat = _open_another_chat(chat, pilot["id"])
        assert _ask(chat, upstream, "Pilot again.").get("reasoning_effort") == "high"


def test_two_models_in_one_chat_are_each_sent_their_own_pick(chat_for, make_user, admin, upstream):
    """In a side chat on dev: no Compare (open-webui/open-webui#34030, fix PR #34064)."""
    pilot_prompt, keeper_prompt = "You steer ships.", "You tend the light."
    controls = {"thinking": THINKING}
    with (
        preset_with_controls(
            admin, controls, name="Harbour pilot", params={"system": pilot_prompt}
        ) as pilot,
        preset_with_controls(
            admin, controls, name="Lighthouse keeper", params={"system": keeper_prompt}
        ) as keeper,
    ):
        chat = chat_for(make_user())
        _open_chat(chat, pilot["id"], keeper["id"])
        menu = _open_menu(chat)
        expect(menu.get_by_text("Harbour pilot", exact=True)).to_be_visible()
        expect(menu.get_by_text("Lighthouse keeper", exact=True)).to_be_visible()
        expect(_control_row(chat, "Thinking")).to_have_count(2)
        chat.page.keyboard.press("Escape")
        _choose(chat, "Thinking", "Low", row=1)

        question = "who keeps watch tonight?"
        upstream.queue(
            reply.text("The pilot.", match=reply.answering(question)),
            reply.text("The keeper.", match=reply.answering(question)),
        )
        send(chat, question)
        expect(replies(chat)).to_have_count(2, timeout=REPLY_TIMEOUT_MS)
        expect(replies(chat).nth(1)).not_to_have_text("", timeout=REPLY_TIMEOUT_MS)
        sent = [body for body in upstream.chat_requests() if reply.answering(question)(body)]

    efforts = {
        body["messages"][0]["content"]: body.get("reasoning_effort")
        for body in sent
        if body["messages"][0]["role"] == "system"
    }
    assert efforts == {pilot_prompt: "medium", keeper_prompt: "low"}


# --------------------------------------------------------------------------- permissions


def _set_chat_permissions(admin, **flags: bool) -> None:
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["chat"].update(flags)
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text


WITHDRAWN = pytest.mark.parametrize("withheld", ["controls", "params"])


def _withheld_panel(chat: ChatSurface, withheld: str) -> Locator:
    """What the withheld permission still hides: the Controls, or their Advanced Params."""
    if withheld == "controls":
        return controls_entry(chat)
    panel = open_chat_controls(chat)
    expect(control_button(panel, "System Prompt")).to_be_visible()
    return control_button(panel, "Advanced Params")


@WITHDRAWN
def test_without_the_permissions_the_controls_are_still_picked_and_sent(
    chat_for, make_user, admin, tuned, preserve, upstream, withheld
):
    preserve("permissions")
    _set_chat_permissions(admin, **{withheld: False})
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "High")

    chat = chat.reload()
    _open_chat(chat, tuned["id"])
    _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_have_accessible_name("Thinking High")
    chat.page.keyboard.press("Escape")
    assert _ask(chat, upstream).get("reasoning_effort") == "high"
    expect(_withheld_panel(chat, withheld)).to_have_count(0)


# --------------------------------------------------------------------------- picks left behind


def _open_profile_settings(page: Page) -> Locator:
    """Settings > Profile, which saves the account's parameters since 3572930d3."""
    open_settings(page)
    page.get_by_role("tab", name="Profile", exact=True).click()
    return page.get_by_role("dialog")


def test_saving_the_profile_settings_keeps_the_picks(chat_for, make_user, tuned, upstream):
    """In a side chat on dev: no pick is sent (no issue filed; fix open-webui/open-webui#34064)."""
    account = make_user()
    chat = chat_for(account)
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "High")

    settings = _open_profile_settings(chat.page)
    with chat.page.expect_response(re.compile(r"/api/v1/users/user/settings/update")):
        settings.get_by_role("button", name="Save", exact=True).click()
    chat.page.keyboard.press("Escape")

    with account.client() as client:
        stored = client.get("/api/v1/users/user/settings").json()
    picks = stored["ui"].get("params", {}).get("model_controls")
    assert picks == {tuned["id"]: {"thinking": "high"}}, (
        "saving Settings > Profile threw away the account's model control picks "
        "(open-webui/open-webui#31997)"
    )
    assert _ask(chat, upstream).get("reasoning_effort") == "high"


def _remove_control(admin, model: dict, key: str) -> None:
    with admin.client() as client:
        stored = client.get("/api/v1/models/model", params={"id": model["id"]}).json()
        stored["params"]["model_controls"].pop(key)
        saved = client.post("/api/v1/models/model/update", json=stored)
    assert saved.status_code == 200, saved.text


def _answers(chat: ChatSurface, upstream, question: str, answer: str, failure: str) -> None:
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send(chat, question)
    expect(replies(chat).last, failure).to_contain_text(answer, timeout=REPLY_TIMEOUT_MS)


def test_a_pick_of_a_removed_control_does_not_block_the_model(
    chat_for, make_user, admin, tuned, upstream
):
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "High")
    _remove_control(admin, tuned, "thinking")

    chat = _open_another_chat(chat, tuned["id"])
    _open_menu(chat)
    expect(_control_row(chat, "Thinking")).to_have_count(0)
    chat.page.keyboard.press("Escape")

    _answers(
        chat,
        upstream,
        "still there?",
        "Still here.",
        "a pick of a removed control fails every message on the model, and nothing clears it "
        "(open-webui/open-webui#31996)",
    )


@WITHDRAWN
def test_a_pick_made_before_the_permission_was_withdrawn_does_not_block_chats(
    chat_for, make_user, admin, tuned, preserve, upstream, withheld
):
    preserve("permissions")
    chat = chat_for(make_user())
    _open_chat(chat, tuned["id"])
    _choose(chat, "Thinking", "High")
    _set_chat_permissions(admin, **{withheld: False})

    chat = chat.reload()
    _open_chat(chat, MOCK_MODEL_ID)
    _answers(
        chat,
        upstream,
        "can I still chat?",
        "You can.",
        "a pick kept from before the permission was withdrawn refuses every message to any model "
        "(open-webui/open-webui#31995)",
    )
