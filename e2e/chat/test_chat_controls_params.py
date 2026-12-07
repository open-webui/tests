"""Journey: parameters set in a chat's Controls reach the model and stay with that chat only.

Under Controls (in the chat input's Model controls menu), Advanced Params adds a parameter from its
Add parameter list and gives it a value of the chat's own: a temperature and a seed set there are
sent to the provider with the next message and with the messages after a reload, and so are top_p,
max_tokens, min_p, the two penalties, the stop sequences (comma separated, `\\n` read as a line
break, a `%` kept as typed), the reasoning effort and the logit bias (`token:bias` pairs sent as a
map). A custom parameter an admin adds there is sent under its name, its value read as JSON when it
is JSON and kept as text when it is not. The chat's own system prompt is sent in place of none,
again after a reload. A new chat starts from the defaults again, and going back and forth between
two chats in the sidebar keeps each chat's values to itself (one test walks both). Two tabs open on
one chat that each change a different setting keep both, and the chat opened again shows and sends
both (#32755, b4a58be19).

The parameters an account saves under Settings > General > Advanced Parameters are sent with
every chat that sets none of its own; a value set in the chat's Controls wins over them, and a
chat value removed again leaves the account's value in force, as on a chat that never changed it.

The switched-back test is red on dev ebc6add67: Default stores the chat's value as null, and that
null replaces the account's value in the request, so no temperature is sent at all
(open-webui/open-webui#32013, fixed by c2a5c7a24).

Discriminates: every other test passes on dev ebc6add67. On a build that sends only the account's
parameters every chat-value test fails (and the switched-back test passes); on one that ignores a
loaded chat's stored parameters the reload, sidebar and system prompt tests fail; on one that
sends the stop field as one word the sampling test fails. In the pre-fix build of 0.12.4
(fdb304be2 reverted) a stop sequence holding `%` keeps the message from sending, so the percent
sign test gets no reply. In a backend copy that keeps custom
values as text both custom parameter tests fail, and one that drops the parameters from a saved
account setting fails the three account tests. On dev 948432b43, a backend copy whose param save
replaces the chat's stored settings with the sent one fails the two tabs test (the system prompt
is gone).

A decimal typed into a whole-number parameter there (num_ctx 32.767, max_tokens, Seed) is refused:
the field goes back to its whole value, which is what is sent, while a fractional one (Temperature)
keeps its decimals. Red on dev 32243bdf7 and c82ceaf1f, which saved and sent 32.767 as is
(open-webui/open-webui#34416); passes since dev a38905a9d.

The tests of one chat's values and of the account's parameters run in the main chat and in a side
chat (`utils/chat_surface.py`); the account's parameters are saved in a page of their own first.
The sidebar and system prompt tests go to another chat through the sidebar and the two
tabs test opens the chat in two browser tabs, so they stay in the main chat. On dev c15f28649 a
side chat sent its own parameters only in part and the account's over them (no filed issue; the
system prompt part is open-webui/open-webui#34027); every variant passes on dev e791cbdde.

Retargeted for 187d2ed3e, whose Advanced Params list only the parameters that are set (picked from
Add parameter, a Remove button for back to the default, an admin's own name typed there) and
3572930d3, which moves the account's parameters to Settings > Profile > Advanced.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import Actor
from harness.chat import ask
from utils.chat_controls import open_chat_controls, open_section
from utils.chat_surface import ChatSurface
from utils.chat_ui import REPLY_TIMEOUT_MS, close_menu, conversation, expect_reply, send
from utils.model_params import add_custom_param, add_param, remove_button, remove_param, set_number
from utils.user_settings import PROFILE_PATH

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_PROMPT = "You answer like a lighthouse keeper."


def _advanced_params(page: Page | ChatSurface) -> Locator:
    panel = open_section(open_chat_controls(page), "Advanced Params")
    expect(panel.get_by_role("combobox", name="Add parameter", exact=True)).to_be_visible()
    return panel


def _set_text(panel: Locator, label: str, value: str) -> None:
    add_param(panel, label)
    panel.get_by_role("textbox", name=label, exact=True).fill(value)


def _set_custom(panel: Locator, name: str, value: str) -> None:
    add_custom_param(panel, name)
    field = panel.get_by_placeholder("Custom Parameter Value").last
    field.fill(value)
    # A name with suggested values keeps what was typed once the field loses focus.
    field.blur()


def _ask(page: Page | ChatSurface, upstream, topic: str = "how cold is the sea today?") -> dict:
    question = f"{topic} {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Brisk.", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Brisk.")
    return next(filter(reply.answering(question), upstream.chat_requests()))


def _system_prompts(request: dict) -> list[str]:
    return [entry["content"] for entry in request["messages"] if entry["role"] == "system"]


def _sidebar_chat(page: Page, title: str) -> Locator:
    open_sidebar = page.get_by_role("button", name="Open Sidebar", exact=True)
    if open_sidebar.is_visible():
        open_sidebar.click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    return sidebar.get_by_role("button", name=title).first


def test_a_temperature_and_seed_set_in_the_chat_are_sent_and_kept(chat_for, make_user, upstream):
    chat = chat_for(make_user())
    page = chat.page
    panel = _advanced_params(chat)
    set_number(panel, "Temperature", "0.3")
    set_number(panel, "Seed", "4242")
    close_menu(chat)

    first = _ask(chat, upstream)
    assert (first.get("temperature"), first.get("seed")) == (0.3, 4242)

    expect(page).to_have_url(re.compile(r"/c/"))
    chat = chat.reload()
    expect_reply(chat, "Brisk.")
    later = _ask(chat, upstream)
    assert (later.get("temperature"), later.get("seed")) == (0.3, 4242)


def test_every_sampling_parameter_set_in_the_chat_reaches_the_provider(
    chat_for, make_user, upstream
):
    """Red in a side chat on dev c15f28649, which ignored its Controls (no filed issue)."""
    chat = chat_for(make_user())
    panel = _advanced_params(chat)
    set_number(panel, "top_p", "0.4")
    set_number(panel, "max_tokens", "321")
    set_number(panel, "min_p", "0.05")
    set_number(panel, "frequency_penalty", "0.5")
    set_number(panel, "presence_penalty", "0.25")
    _set_text(panel, "Stop Sequence", "END,HALT,\\n")
    add_param(panel, "Reasoning Effort")
    panel.get_by_placeholder("Enter reasoning effort").fill("high")
    chat.page.get_by_role("option", name="high", exact=True).click()
    expect(panel.get_by_placeholder("Enter reasoning effort")).to_have_value("high")
    _set_text(panel, "logit_bias", "5432:100, 413:-100")
    close_menu(chat)

    request = _ask(chat, upstream)

    sent = {key: request.get(key) for key in EXPECTED_SAMPLING}
    assert sent == EXPECTED_SAMPLING


EXPECTED_SAMPLING = {
    "top_p": 0.4,
    "max_tokens": 321,
    "min_p": 0.05,
    "frequency_penalty": 0.5,
    "presence_penalty": 0.25,
    "stop": ["END", "HALT", "\n"],
    "reasoning_effort": "high",
    "logit_bias": {"5432": 100, "413": -100},
}


def test_a_stop_sequence_with_a_percent_sign_is_sent_as_typed(chat_for, make_user, upstream):
    """#32649 (fix fdb304be2): a `%` in a stop sequence kept every message from sending.

    Red in a side chat on dev c15f28649, which ignored its Controls (no filed issue)."""
    chat = chat_for(make_user())
    _set_text(_advanced_params(chat), "Stop Sequence", "100%,END")
    close_menu(chat)

    request = _ask(chat, upstream)

    assert request.get("stop") == ["100%", "END"]


def test_an_admins_custom_parameter_is_sent_under_its_name(chat_for, make_user, upstream):
    chat = chat_for(make_user(role="admin"))
    _set_custom(_advanced_params(chat), "repetition_penalty", "1.15")
    close_menu(chat)

    request = _ask(chat, upstream)
    assert request.get("repetition_penalty") == 1.15


def test_custom_parameters_are_sent_as_json_or_as_text(chat_for, make_user, upstream):
    chat = chat_for(make_user(role="admin"))
    panel = _advanced_params(chat)
    _set_custom(panel, "chat_template_kwargs", '{"enable_thinking": false, "levels": [1, 2]}')
    _set_custom(panel, "verbosity", "low and slow")
    close_menu(chat)

    request = _ask(chat, upstream)

    assert request.get("chat_template_kwargs") == {"enable_thinking": False, "levels": [1, 2]}
    assert request.get("verbosity") == "low and slow"


def test_each_chat_keeps_its_own_values_when_switching_in_the_sidebar(
    page_for, make_user, upstream
):
    page = page_for(make_user())
    panel = _advanced_params(page)
    set_number(panel, "Temperature", "0.3")
    close_menu(page)
    assert _ask(page, upstream, "tuned chat").get("temperature") == 0.3

    page.get_by_role("link", name="New Chat").first.click()
    expect(page).not_to_have_url(re.compile(r"/c/"))
    assert "temperature" not in _ask(page, upstream, "plain chat")

    _sidebar_chat(page, "tuned chat").click()
    expect(conversation(page).get_by_text("tuned chat")).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    panel = _advanced_params(page)
    expect(remove_button(panel, "Temperature")).to_be_visible()
    expect(panel.get_by_role("spinbutton", name="Temperature")).to_have_value("0.3")
    close_menu(page)
    assert _ask(page, upstream, "tuned again").get("temperature") == 0.3

    _sidebar_chat(page, "plain chat").click()
    expect(conversation(page).get_by_text("plain chat")).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    panel = _advanced_params(page)
    expect(remove_button(panel, "Temperature")).to_have_count(0)
    close_menu(page)
    assert "temperature" not in _ask(page, upstream, "plain again")


def test_a_chats_system_prompt_is_kept_after_a_reload_and_stays_in_that_chat(
    page_for, make_user, upstream
):
    page = page_for(make_user())
    open_chat_controls(page).get_by_role("textbox", name="System Prompt", exact=True).fill(
        CHAT_PROMPT
    )
    close_menu(page)
    assert _system_prompts(_ask(page, upstream)) == [CHAT_PROMPT]

    expect(page).to_have_url(re.compile(r"/c/"))
    page.reload()
    expect_reply(page, "Brisk.")
    assert _system_prompts(_ask(page, upstream)) == [CHAT_PROMPT]

    page.get_by_role("link", name="New Chat").first.click()
    expect(page).not_to_have_url(re.compile(r"/c/"))
    assert _system_prompts(_ask(page, upstream)) == []


@contextmanager
def _saved_setting(page: Page) -> Iterator[None]:
    """Waits until the chat's Controls change the block makes is stored."""
    with page.expect_response(
        lambda response: response.url.endswith("/params") and response.request.method == "PATCH"
    ) as saved:
        yield
    assert saved.value.ok, saved.value.text()


def test_two_tabs_changing_different_settings_keep_both(page_for, make_user, upstream):
    account = make_user()
    opener = f"good morning {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Fog again.", match=reply.answering(opener)))
    with account.client() as client:
        turn, _ = ask(client, opener)
    first = page_for(account, path=f"/c/{turn.chat_id}")
    second = page_for(account, path=f"/c/{turn.chat_id}")
    expect_reply(first, "Fog again.")
    expect_reply(second, "Fog again.")

    prompt_box = open_chat_controls(first).get_by_role("textbox", name="System Prompt", exact=True)
    with _saved_setting(first):
        prompt_box.fill(CHAT_PROMPT)
        prompt_box.blur()
    panel = _advanced_params(second)
    with _saved_setting(second):
        add_param(panel, "Temperature")

    with account.client() as client:
        stored = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"].get("params", {})
    assert (stored.get("system"), stored.get("temperature")) == (CHAT_PROMPT, 0.8), (
        f"one tab's change wiped the other's: {stored} (#32755)"
    )

    reopened = page_for(account, path=f"/c/{turn.chat_id}")
    expect_reply(reopened, "Fog again.")
    panel = _advanced_params(reopened)
    expect(panel.get_by_role("textbox", name="System Prompt", exact=True)).to_have_value(
        CHAT_PROMPT
    )
    expect(panel.get_by_role("spinbutton", name="Temperature")).to_have_value("0.8")
    close_menu(reopened)
    request = _ask(reopened, upstream)
    assert (_system_prompts(request), request.get("temperature")) == ([CHAT_PROMPT], 0.8)


# --------------------------------------------------------------------------- account defaults


def _account_parameters(page: Page) -> Locator:
    """Settings > Profile with its Advanced Parameters open."""
    settings = page.get_by_role("dialog")
    settings.get_by_text("Advanced", exact=True).click()
    settings.get_by_text("Advanced Parameters", exact=True).click()
    expect(settings.get_by_role("combobox", name="Add parameter", exact=True)).to_be_visible()
    return settings


def _save_account_parameters(page: Page, values: dict[str, str]) -> None:
    """Sets each spinbutton parameter under Settings > Profile > Advanced and saves."""
    settings = _account_parameters(page)
    for label, value in values.items():
        set_number(settings, label, value)
    with page.expect_response(lambda response: "/user/settings/update" in response.url):
        settings.get_by_role("button", name="Save", exact=True).click()


@pytest.fixture
def tuned_account(make_user) -> Actor:
    return make_user()


def test_the_accounts_saved_parameters_reach_a_new_chat(
    page_for, chat_for, tuned_account, upstream
):
    page = page_for(tuned_account, path=PROFILE_PATH)
    _save_account_parameters(page, {"Temperature": "0.6", "max_tokens": "200"})
    chat = chat_for(tuned_account)

    request = _ask(chat, upstream)

    assert (request.get("temperature"), request.get("max_tokens")) == (0.6, 200)


def test_a_decimal_typed_into_a_whole_number_parameter_is_refused(
    page_for, chat_for, tuned_account, upstream
):
    """#34416: num_ctx typed as 32.767 was saved and sent to the model as is."""
    page = page_for(tuned_account, path=PROFILE_PATH)
    settings = _account_parameters(page)
    decimals = {"num_ctx (Ollama)": "32.767", "max_tokens": "200.4", "Seed": "41.6"}
    kept = {}
    for label, decimal in decimals.items():
        add_param(settings, label)
        field = settings.get_by_role("spinbutton", name=label, exact=True)
        expect(field).to_have_value(re.compile(r"^\d+$"))
        kept[label] = field.input_value()
        field.fill(decimal)
        field.blur()
        expect(field, f"{label} kept the decimal {decimal} (#34416)").to_have_value(kept[label])
    set_number(settings, "Temperature", "0.65")
    with page.expect_response(lambda response: "/user/settings/update" in response.url):
        settings.get_by_role("button", name="Save", exact=True).click()
    chat = chat_for(tuned_account)

    request = _ask(chat, upstream)

    sent = tuple(request.get(key) for key in ("num_ctx", "max_tokens", "seed", "temperature"))
    expected = (*(int(value) for value in kept.values()), 0.65)
    assert sent == expected, (
        f"num_ctx 32.767, max_tokens 200.4, Seed 41.6 and Temperature 0.65 were sent as {sent}, "
        f"not as {expected} (open-webui/open-webui#34416)"
    )


def test_a_chat_value_wins_over_the_accounts_saved_one(page_for, chat_for, tuned_account, upstream):
    """Red in a side chat on dev c15f28649, which ignored its Controls (no filed issue)."""
    page = page_for(tuned_account, path=PROFILE_PATH)
    _save_account_parameters(page, {"Temperature": "0.6", "max_tokens": "200"})
    chat = chat_for(tuned_account)
    set_number(_advanced_params(chat), "Temperature", "0.2")
    close_menu(chat)

    request = _ask(chat, upstream)

    assert (request.get("temperature"), request.get("max_tokens")) == (0.2, 200)


def test_a_chat_value_switched_back_to_default_leaves_the_accounts_one(
    page_for, chat_for, tuned_account, upstream
):
    """Red in a side chat on dev c15f28649, which ignored its Controls (no filed issue)."""
    page = page_for(tuned_account, path=PROFILE_PATH)
    _save_account_parameters(page, {"Temperature": "0.6"})
    chat = chat_for(tuned_account)
    panel = _advanced_params(chat)
    set_number(panel, "Temperature", "0.2")
    remove_param(panel, "Temperature")
    close_menu(chat)

    request = _ask(chat, upstream)

    assert request.get("temperature") == 0.6, (
        "Temperature was removed from the chat's Controls, yet the account's saved 0.6 was not "
        "sent (open-webui/open-webui#32013)"
    )
