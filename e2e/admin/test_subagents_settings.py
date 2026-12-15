"""Journey: an admin sets up sub-agents, and the model is offered delegation only while allowed.

Each setting of the tab (enable, max concurrent, max background, max iterations, max output and
the system prompt) is typed in, saved and read back after a reload of the tab and from the
settings API. A further instance shows the tab starting from the environment variables of the
same names, and another one from the built-in defaults. The switch decides what the tab shows: the
limits appear only while sub-agents are on, and a switch turned off stays off after a reload.
Turning sub-agents off withdraws the delegation tool (and the timer that comes with it) from what
the model is offered. Unticking Sub-agents in a model's editor withdraws the tool from that model
alone. The global Models picker (`SUBAGENTS_MODEL_IDS`, 0.14.0) selects, removes and clears
allowed sub-agent models and persists across reloads.

Since dev 8522af2d6 every sub-agent of a chat works on after the reply ends, so the tab has no
switch for background sub-agents any more and the Max background limit shows with the others. The
test of that switch went with it, and the test that a switched off setting stays off now turns
Enable sub-agents off. These tests cover what e2e/admin/test_subagents_settings_page.py checked
(the background limit showing once sub-agents are on, saving and reading back), so that module was
folded in here.

Discriminates: passes on dev 176d31d1d. In a frontend copy the save and reload test fails when
the save sends the max output for the max iterations or the max iterations for the max
background, or when the tab reads the system prompt back as empty; the off-and-on tests fail when
the save always sends sub-agents as on, or resets the limits while off; the visibility test fails
when the limits show while off; the env test fails when the tab ignores what it loads; the model
test fails when the Sub-agents tick cannot be unticked. In a backend copy the offered-tools tests
fail when the tool is offered whatever the setting says (or never) or when the model's tick is
ignored; the tab tests fail when the max output is not stored, when a default differs or when its
environment variable is ignored. The model test was
retargeted for 8d0ff76f2, whose Sub-agents switch sits in the editor's Builtin Tools section:
it passes on dev 76ad6f97c (3 of 3) and fails in a build of it whose save leaves the builtin
tools as loaded. Retargeted for ac43aee1b, which renamed the "Enable sub-agents" and "Sub-agents"
switches to "Enable subagents" and "Subagents": passes on dev 5168c0b61 (5 of 5).
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from harness import upstream as reply
from harness.actors import admin_of
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from utils.admin_settings import save
from utils.chat_ui import chat_input, expect_reply, send
from utils.model_editor import section
from utils.model_selector import model_search

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
# the limits default to none (an empty field) since f0cc1bb86
BUILT_IN_DEFAULTS = {
    "ENABLE_SUBAGENTS": False,
    "SUBAGENTS_MAX_CONCURRENT": None,
    "SUBAGENTS_MAX_ASYNC": None,
    "SUBAGENTS_MAX_ITERATIONS": None,
    "SUBAGENTS_MAX_OUTPUT": None,
    "SUBAGENTS_SYSTEM_PROMPT": "",
    "SUBAGENTS_MODEL_IDS": [],
}
FROM_THE_ENVIRONMENT = {
    "ENABLE_SUBAGENTS": True,
    "SUBAGENTS_MAX_CONCURRENT": 7,
    "SUBAGENTS_MAX_ASYNC": 5,
    "SUBAGENTS_MAX_ITERATIONS": 12,
    "SUBAGENTS_MAX_OUTPUT": 4000,
    "SUBAGENTS_SYSTEM_PROMPT": "Answer in one line, as the harbour master would.",
}


def _tab(page: Page) -> Locator:
    """The Subagents settings dialog already open in `page`."""
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("switch", name="Enable subagents")).to_be_visible()
    return settings


def _open_tab(page: Page) -> Locator:
    """The Subagents settings, freshly loaded from the server."""
    page.goto("/admin/settings/subagents")
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    return _tab(page)


def _fields(settings: Locator) -> dict[str, Locator]:
    return {
        "ENABLE_SUBAGENTS": settings.get_by_role("switch", name="Enable subagents"),
        "SUBAGENTS_MAX_CONCURRENT": settings.get_by_label("Max concurrent"),
        "SUBAGENTS_MAX_ASYNC": settings.get_by_label("Max background"),
        "SUBAGENTS_MAX_ITERATIONS": settings.get_by_label("Max iterations"),
        "SUBAGENTS_MAX_OUTPUT": settings.get_by_label("Max output"),
        "SUBAGENTS_SYSTEM_PROMPT": settings.get_by_label("System prompt"),
    }


def _expect_shown(settings: Locator, values: dict) -> None:
    for name, field in _fields(settings).items():
        if isinstance(values[name], bool):
            expect(field).to_be_checked(checked=values[name])
        else:
            expect(field).to_have_value("" if values[name] is None else str(values[name]))


def _stored(admin) -> dict:
    with admin.client() as client:
        current = client.get(SUBAGENTS[0])
    current.raise_for_status()
    return current.json()


def _start_with(admin, **values) -> None:
    """Store the sub-agent settings the test starts from; call it after `preserve(SUBAGENTS)`."""
    with admin.client() as client:
        current = client.get(SUBAGENTS[0])
        current.raise_for_status()
        client.post(SUBAGENTS[1], json={**current.json(), **values}).raise_for_status()


def _offered(request: dict) -> dict[str, dict]:
    return {tool["function"]["name"]: tool["function"] for tool in request.get("tools") or []}


def _ask_here(page: Page, question: str, upstream) -> dict:
    """The request the provider got for `question`, asked in the chat already open."""
    upstream.queue(reply.text("Noted.", match=reply.answering(question)))
    expect(chat_input(page)).to_be_visible()
    send(page, question)
    expect_reply(page, "Noted.")
    return next(filter(reply.answering(question), upstream.chat_requests()))


def _ask_in_new_chat(page: Page, question: str, upstream, *, model: str = MOCK_MODEL_ID) -> dict:
    """The request the provider got for `question`, asked in a chat of its own."""
    page.goto(f"/?models={model}")
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    return _ask_here(page, question, upstream)


def test_every_subagent_setting_saves_and_survives_a_reload(page_for, make_user, admin, preserve):
    preserve(SUBAGENTS)
    _start_with(admin, ENABLE_SUBAGENTS=False, SUBAGENTS_MODEL_IDS=[])
    prompt = f"Report in two lines only, batch {uuid.uuid4().hex[:6]}."
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/subagents")
    settings = _tab(admin_page)
    fields = _fields(settings)
    fields["ENABLE_SUBAGENTS"].click()
    fields["SUBAGENTS_MAX_CONCURRENT"].fill("3")
    fields["SUBAGENTS_MAX_ASYNC"].fill("2")
    fields["SUBAGENTS_MAX_ITERATIONS"].fill("11")
    fields["SUBAGENTS_MAX_OUTPUT"].fill("5000")
    fields["SUBAGENTS_SYSTEM_PROMPT"].fill(prompt)
    save(settings)

    expected = {
        "ENABLE_SUBAGENTS": True,
        "SUBAGENTS_MAX_CONCURRENT": 3,
        "SUBAGENTS_MAX_ASYNC": 2,
        "SUBAGENTS_MAX_ITERATIONS": 11,
        "SUBAGENTS_MAX_OUTPUT": 5000,
        "SUBAGENTS_SYSTEM_PROMPT": prompt,
        "SUBAGENTS_MODEL_IDS": [],
    }
    assert _stored(admin) == expected
    _expect_shown(_open_tab(admin_page), expected)


def test_switching_sub_agents_off_keeps_the_limits_for_when_they_come_back(
    page_for, make_user, admin, preserve
):
    preserve(SUBAGENTS)
    _start_with(admin, ENABLE_SUBAGENTS=False)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/subagents")
    settings = _tab(admin_page)
    fields = _fields(settings)
    fields["ENABLE_SUBAGENTS"].click()
    fields["SUBAGENTS_MAX_CONCURRENT"].fill("4")
    fields["SUBAGENTS_MAX_ITERATIONS"].fill("9")
    fields["SUBAGENTS_MAX_OUTPUT"].fill("8000")
    fields["SUBAGENTS_SYSTEM_PROMPT"].fill("Keep it short.")
    save(settings)

    settings = _open_tab(admin_page)
    _fields(settings)["ENABLE_SUBAGENTS"].click()
    save(settings)
    assert _stored(admin)["ENABLE_SUBAGENTS"] is False

    settings = _open_tab(admin_page)
    fields = _fields(settings)
    expect(fields["ENABLE_SUBAGENTS"], "the switched off setting is on again").not_to_be_checked()
    expect(fields["SUBAGENTS_MAX_CONCURRENT"]).to_have_count(0)
    fields["ENABLE_SUBAGENTS"].click()
    expect(fields["SUBAGENTS_MAX_CONCURRENT"]).to_have_value("4")
    expect(fields["SUBAGENTS_MAX_ITERATIONS"]).to_have_value("9")
    expect(fields["SUBAGENTS_MAX_OUTPUT"]).to_have_value("8000")
    expect(fields["SUBAGENTS_SYSTEM_PROMPT"]).to_have_value("Keep it short.")


def test_the_limits_show_only_while_sub_agents_are_on(page_for, make_user, admin, preserve):
    preserve(SUBAGENTS)
    _start_with(admin, ENABLE_SUBAGENTS=False)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/subagents")
    settings = _tab(admin_page)
    fields = _fields(settings)

    for name in list(fields)[1:]:
        expect(fields[name]).to_have_count(0)

    fields["ENABLE_SUBAGENTS"].click()
    for name in list(fields)[1:]:
        expect(fields[name], f"{name} did not show once subagents were on").to_be_visible()
    expect(settings.get_by_role("switch", name=re.compile(r"background", re.I))).to_have_count(0)

    fields["ENABLE_SUBAGENTS"].click()
    for name in list(fields)[1:]:
        expect(fields[name]).to_have_count(0)


@pytest.mark.slow
def test_the_tab_starts_from_the_environment_variables(instance_with, page_for):
    booted = instance_with(
        {
            "ENABLE_SUBAGENTS": "true",
            "SUBAGENTS_MAX_CONCURRENT": "7",
            "SUBAGENTS_MAX_ASYNC": "5",
            "SUBAGENTS_MAX_ITERATIONS": "12",
            "SUBAGENTS_MAX_OUTPUT": "4000",
            "SUBAGENTS_SYSTEM_PROMPT": FROM_THE_ENVIRONMENT["SUBAGENTS_SYSTEM_PROMPT"],
        }
    )
    page = page_for(admin_of(booted), path="/admin/settings/subagents")

    _expect_shown(_tab(page), FROM_THE_ENVIRONMENT)


@pytest.mark.slow
def test_the_tab_starts_from_the_built_in_defaults(instance_with, page_for):
    # a fresh instance, since the shared one's settings may have been changed
    booted = instance_with({"ENABLE_SUBAGENTS": "false"})
    page = page_for(admin_of(booted), path="/admin/settings/subagents")

    settings = _tab(page)
    fields = _fields(settings)
    expect(fields["ENABLE_SUBAGENTS"]).not_to_be_checked()
    fields["ENABLE_SUBAGENTS"].click()
    _expect_shown(settings, {**BUILT_IN_DEFAULTS, "ENABLE_SUBAGENTS": True})
    with booted.client() as client:
        current = client.get(SUBAGENTS[0])
        current.raise_for_status()
        assert current.json() == BUILT_IN_DEFAULTS


def test_the_model_is_offered_delegation_only_while_sub_agents_are_on(
    page_for, make_user, admin, preserve, upstream
):
    preserve(SUBAGENTS)
    _start_with(admin, ENABLE_SUBAGENTS=True)
    admin_page = page_for(make_user(role="admin"), path=f"/?models={MOCK_MODEL_ID}")
    on = _ask_here(admin_page, "is delegation on?", upstream)

    settings = _open_tab(admin_page)
    _fields(settings)["ENABLE_SUBAGENTS"].click()
    save(settings)
    off = _ask_in_new_chat(admin_page, "is delegation off?", upstream)

    assert {"delegate_task", "timer"} <= set(_offered(on))
    assert not {"delegate_task", "timer"} & set(_offered(off))
    assert _offered(off), "the model was offered no tools at all, so this shows nothing"


@pytest.fixture
def model_with_delegation(admin, preserve):
    """A model every account may use, with delegation on and the model's own tick untouched."""
    preserve(SUBAGENTS)
    _start_with(admin, ENABLE_SUBAGENTS=True)
    model_id = f"helper-{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": model_id,
                "meta": {},
                "params": {},
                "access_grants": [EVERYONE_READS],
            },
        )
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        yield model_id
        client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_unticking_sub_agents_in_a_models_editor_withdraws_delegation_from_that_model(
    page_for, make_user, model_with_delegation, upstream
):
    admin_page = page_for(
        make_user(role="admin"), path=f"/workspace/models/edit?id={model_with_delegation}"
    )
    editor = admin_page.get_by_role("main")
    subagents_tick = section(editor, "Builtin Tools").get_by_role("switch", name="Subagents")
    expect(subagents_tick).to_have_attribute("aria-checked", "true")
    subagents_tick.click()
    admin_page.get_by_role("button", name="Save & Update").click()
    expect(admin_page.get_by_role("button", name="Save & Update")).to_have_count(0)

    without = _ask_in_new_chat(
        admin_page, "may this model delegate?", upstream, model=model_with_delegation
    )
    plain = _ask_in_new_chat(admin_page, "may the plain model delegate?", upstream)

    assert not {"delegate_task", "timer"} & set(_offered(without))
    assert _offered(without), "the model was offered no tools at all, so this shows nothing"
    assert "delegate_task" in _offered(plain)


@pytest.fixture
def two_subagent_models(upstream, admin):
    """Two provider models refreshed on the instance so they appear in the sub-agent picker."""
    tag = uuid.uuid4().hex[:6]
    first = f"sub-alpha-{tag}"
    second = f"sub-beta-{tag}"
    upstream.models.extend([first, second])
    with admin.client() as client:
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    try:
        yield first, second
    finally:
        for model_id in (first, second):
            if model_id in upstream.models:
                upstream.models.remove(model_id)
        with admin.client() as client:
            client.get("/api/models", params={"refresh": "true"})


def _subagent_models_trigger(settings: Locator) -> Locator:
    return settings.get_by_role("button", name=re.compile(r"^(Current Model|Selected model:)"))


def _toggle_subagent_model(page: Page, trigger: Locator, model_id: str) -> None:
    if trigger.get_attribute("aria-expanded") != "true":
        trigger.click()
    search = model_search(page)
    expect(search).to_be_visible()
    search.fill(model_id)
    option = page.get_by_role("listbox", name="Available models").get_by_role(
        "option", name=f"Select {model_id} model"
    )
    expect(option).to_have_count(1)
    option.click()


def test_global_subagent_allowed_models_save_remove_clear_and_survive_reloads(
    page_for, make_user, admin, preserve, two_subagent_models
):
    preserve(SUBAGENTS)
    first, second = two_subagent_models
    _start_with(admin, ENABLE_SUBAGENTS=True, SUBAGENTS_MODEL_IDS=[])
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/subagents")
    settings = _tab(admin_page)
    trigger = _subagent_models_trigger(settings)
    clear_button = settings.get_by_role("button", name="Clear", exact=True)
    expect(trigger).to_have_text("Current Model")
    expect(clear_button).to_have_count(0)

    _toggle_subagent_model(admin_page, trigger, first)
    _toggle_subagent_model(admin_page, trigger, second)
    admin_page.keyboard.press("Escape")
    expect(trigger).to_have_attribute("aria-expanded", "false")
    expect(trigger).to_have_text(f"{first} +1")
    expect(clear_button).to_be_visible()
    save(settings)

    assert _stored(admin)["SUBAGENTS_MODEL_IDS"] == [first, second]

    settings = _open_tab(admin_page)
    trigger = _subagent_models_trigger(settings)
    clear_button = settings.get_by_role("button", name="Clear", exact=True)
    expect(trigger, "saved allowed models did not reload").to_have_text(f"{first} +1")
    expect(clear_button).to_be_visible()

    _toggle_subagent_model(admin_page, trigger, first)
    admin_page.keyboard.press("Escape")
    expect(trigger).to_have_attribute("aria-expanded", "false")
    expect(trigger).to_have_text(second)
    save(settings)

    assert _stored(admin)["SUBAGENTS_MODEL_IDS"] == [second]

    settings = _open_tab(admin_page)
    trigger = _subagent_models_trigger(settings)
    clear_button = settings.get_by_role("button", name="Clear", exact=True)
    expect(trigger, "remaining allowed model did not reload").to_have_text(second)

    clear_button.click()
    expect(trigger).to_have_text("Current Model")
    expect(clear_button).to_have_count(0)
    save(settings)

    assert _stored(admin)["SUBAGENTS_MODEL_IDS"] == []
    settings = _open_tab(admin_page)
    expect(_subagent_models_trigger(settings)).to_have_text("Current Model")
    expect(settings.get_by_role("button", name="Clear", exact=True)).to_have_count(0)
