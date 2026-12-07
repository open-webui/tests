"""Journey: Builtin Tools switches render their defaults in the editor and gate only their tools.

A fresh admin's preset on the scripted model has every capability on but File Context (so a file
attached in the chat is read through the file tools), Web Search and Image Generation as default
features, and the admin turns on channels, user webhooks, folder tasks, web search and image
generation, so every builtin tool category shows under Builtin Tools in the model editor. All 15
on-by-default category switches render checked and Visualizations renders unchecked. Unticking one
on-by-default category (Calendar) removes only its tools from the next chat, and ticking
Visualizations offers `render_visualization` alone and changes nothing else. The full 15-category
matrix runs over HTTP in integration/models/test_model_builtin_tool_families.py. The Time &
Calculation category and the Builtin Tools capability as a whole are covered in
e2e/models/test_model_editor.py, Sub-agents in e2e/admin/test_subagents_settings.py and the Code
Interpreter is legacy and left out.

Discriminates: passes on dev a5f6748ce (build 487e2e763) after d11d602db merged the calendar
create/update/delete tools into `manage_calendar_event`, proving the Calendar (on by default) and
Visualizations (off by default) editor round-trips plus all 16 default switch states. In a backend
copy whose builtin tools ignore the model's `meta.builtinTools` switches or in a frontend build
whose editor saves Builtin Tools as loaded both round-trips fail; the full 15-category matrix is
proven in integration/models/test_model_builtin_tool_families.py.
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import Page, expect

from harness.channel_chat import serve_openai_images
from harness.image_engines import IMAGES_CONFIG, save_image_settings
from harness.prompt_caching import ADMIN_CONFIG, CAPABILITIES
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results
from utils.cached_chat import attach
from utils.model_editor import (
    chat_on,
    chat_path,
    offered_tool_names,
    open_chat_on,
    open_editor,
    save,
    sent_request,
    set_checkbox,
    switches,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

DEFAULT_ON_LABELS = (
    "Ask User",
    "Memory",
    "Chat History",
    "Users",
    "Notes",
    "Knowledge Base",
    "Files",
    "Channels",
    "Notifications",
    "Web Search",
    "Image Generation",
    "To-dos",
    "Tasks",
    "Automations",
    "Calendar",
)
CALENDAR_TOOLS = {
    "list_calendars",
    "search_calendar_events",
    "manage_calendar_event",
}
HARBOUR_NOTES = ("harbour.txt", "Berth 3 is reserved for the pilot boat.")


@pytest.fixture
def every_category_on(admin, preserve, listener) -> None:
    """Channels, user webhooks, folder tasks, web search and image generation on for everyone."""
    preserve("admin_config", RETRIEVAL_CONFIG, IMAGES_CONFIG)
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        enabled = {
            **current,
            "ENABLE_CHANNELS": True,
            "ENABLE_USER_WEBHOOKS": True,
            "ENABLE_TASKS": True,
        }
        saved = client.post(ADMIN_CONFIG, json=enabled)
        assert saved.status_code == 200, saved.text
        save_web_settings(client, **serve_search_results(listener, []))
        save_image_settings(client, **serve_openai_images(listener))


@pytest.fixture
def builder(make_user):
    """A fresh admin; the models it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for model in client.get("/api/v1/models/list").json().get("items", []):
            if model["user_id"] == account.id:
                client.post("/api/v1/models/model/delete", json={"id": model["id"]})


@pytest.fixture
def preset(builder, every_category_on) -> dict:
    """Every capability on but File Context, with Web Search and Image Generation by default."""
    model = {
        "id": f"toolbox-{uuid.uuid4().hex[:8]}",
        "name": f"Harbour toolbox {uuid.uuid4().hex[:6]}",
    }
    meta = {
        "capabilities": CAPABILITIES,
        "defaultFeatureIds": ["web_search", "image_generation"],
    }
    with builder.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json={
                **model,
                "base_model_id": MOCK_MODEL_ID,
                "meta": meta,
                "params": {},
                "access_grants": [EVERYONE_READS],
            },
        )
    assert created.status_code == 200, created.text
    return model


def offered_with_a_file(
    page: Page, upstream, model: dict, question: str, *, navigate: bool = True
) -> set[str]:
    if navigate:
        open_chat_on(page, model)
    else:
        chat_on(page, model)
    attach(page, *HARBOUR_NOTES)
    expect(page.locator("form").get_by_text(HARBOUR_NOTES[0])).to_be_visible()
    return offered_tool_names(sent_request(page, upstream, question))


def test_editor_defaults_and_unticking_a_category_leaves_only_its_tools_out(
    page_for, builder, preset, upstream
):
    page = page_for(builder, path=chat_path(preset))
    before = offered_with_a_file(page, upstream, preset, "which berth is free?", navigate=False)
    assert CALENDAR_TOOLS <= before, f"not offered while ticked: {sorted(CALENDAR_TOOLS - before)}"

    editor = open_editor(page, preset)
    builtin = switches(editor, "Builtin Tools")
    for label in DEFAULT_ON_LABELS:
        expect(builtin.get_by_role("switch", name=label, exact=True)).to_have_attribute(
            "aria-checked", "true"
        )
    expect(builtin.get_by_role("switch", name="Visualizations", exact=True)).to_have_attribute(
        "aria-checked", "false"
    )
    set_checkbox(editor, "Builtin Tools", "Calendar", False)
    save(editor)

    after = offered_with_a_file(page, upstream, preset, "which berth is free now?")
    assert not CALENDAR_TOOLS & after, (
        f"still offered once unticked: {sorted(CALENDAR_TOOLS & after)}"
    )
    lost, gained = before - CALENDAR_TOOLS - after, after - before
    assert not lost and not gained, (
        f"other tools changed: lost {sorted(lost)}, gained {sorted(gained)}"
    )


def test_ticking_visualizations_offers_the_drawing_tool_alone(page_for, builder, preset, upstream):
    page = page_for(builder, path=chat_path(preset))
    before = offered_with_a_file(page, upstream, preset, "draw the tide for me", navigate=False)
    assert "render_visualization" not in before, "Visualizations was offered before it was ticked"

    editor = open_editor(page, preset)
    set_checkbox(editor, "Builtin Tools", "Visualizations", True)
    save(editor)

    after = offered_with_a_file(page, upstream, preset, "draw the tide for me now")
    assert after - before == {"render_visualization"}, (
        f"ticking Visualizations offered {sorted(after - before)}"
    )
    assert not before - after, f"ticking Visualizations dropped {sorted(before - after)}"
