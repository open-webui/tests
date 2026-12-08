"""Journey: each Builtin Tools category toggled in model settings gates only its own tools.

A fresh admin's preset on the scripted model has every capability on but File Context (so a file
attached in the chat is read through the file tools), and the admin turns on channels, user
webhooks, folder tasks, web search and image generation, so a chat with a file attached and
memory, web search and image generation active is offered every builtin tool category the instance
has. Switching one category off in `meta.builtinTools` leaves that category's tools out and
changes no other tool, and switching it back on offers the exact original tool set again. Tools
shared between Files and Knowledge Base (`view_file`, `display_file`) stay offered while either
category is on and drop once both are off. Visualizations, off by default since 0.13.4, works the
other way, offering `render_visualization` alone once switched on and dropping it again when
switched off. Integration twin of the family matrix in
e2e/models/test_model_builtin_tool_families.py, plus the Models family added in v0.14.0 (9421624f4).

Discriminates: passes on dev d740c114f. In a backend copy whose builtin tools ignore the model's
`meta.builtinTools` switches every category case fails (the category's tools stay offered when
switched off, or `render_visualization` is offered before it is switched on).
"""

from __future__ import annotations

import uuid

import pytest

from harness import upstream as reply
from harness.channel_chat import serve_openai_images
from harness.chat import ask
from harness.image_engines import IMAGES_CONFIG, save_image_settings
from harness.prompt_caching import ADMIN_CONFIG, CAPABILITIES
from harness.python_tools import EVERYONE_READS
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

# `meta.builtinTools` key and every tool exclusive to that category on this setup
FAMILIES = {
    "user_input": {"ask_user"},
    "memory": {
        "search_memories",
        "list_memory_paths",
        "read_memory_path",
        "list_memories",
        "update_memory",
    },
    "chats": {"search_chats", "view_chat"},
    "users": {"search_users"},
    "notes": {"search_notes", "view_note", "manage_note"},
    "knowledge": {
        "search_knowledge_bases",
        "query_knowledge_bases",
        "grep_knowledge_files",
        "search_knowledge_files",
        "query_knowledge_files",
    },
    "files": {"list_chat_files", "query_chat_files", "grep_chat_files"},
    "channels": {
        "search_channels",
        "search_channel_messages",
        "view_channel_message",
    },
    "notifications": {"notify"},
    "web_search": {"search_web", "fetch_url"},
    "image_generation": {"generate_image"},
    "todos": {"write_todos"},
    "tasks": {"search_tasks", "manage_task"},
    "automations": {
        "manage_automation",
        "list_automations",
    },
    "calendar": {
        "list_calendars",
        "search_calendar_events",
        "manage_calendar_event",
    },
    "models": {"manage_model"},
}
SHARED_FILE_TOOLS = {"view_file", "display_file"}
HARBOUR_NOTES = ("harbour.txt", "Berth 3 is reserved for the pilot boat.")
ALL_FEATURES = {"memory": True, "web_search": True, "image_generation": True}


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
    form = {
        "id": f"toolbox-{uuid.uuid4().hex[:8]}",
        "base_model_id": MOCK_MODEL_ID,
        "name": f"Harbour toolbox {uuid.uuid4().hex[:6]}",
        "meta": {
            "capabilities": CAPABILITIES,
            "defaultFeatureIds": ["web_search", "image_generation"],
        },
        "params": {},
        "access_grants": [EVERYONE_READS],
    }
    with builder.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    return form


@pytest.fixture
def attached_file(builder) -> dict:
    name, content = HARBOUR_NOTES
    with builder.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (name, content.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, uploaded.text
    return {"type": "file", "id": uploaded.json()["id"], "name": name}


def _set_builtin_tools(actor, model: dict, switches: dict[str, bool]) -> None:
    updated_form = {
        **model,
        "meta": {**model["meta"], "builtinTools": switches},
    }
    with actor.client() as client:
        saved = client.post("/api/v1/models/model/update", json=updated_form)
        assert saved.status_code == 200, saved.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()


def _offered_with_a_file(actor, upstream, model: dict, attachment: dict, prompt: str) -> set[str]:
    question = f"{prompt} {uuid.uuid4().hex[:8]}"
    answering = reply.answering(question)
    upstream.queue(reply.text("noted", match=answering))
    with actor.client() as client:
        ask(client, question, model=model["id"], chat_files=[attachment], features=ALL_FEATURES)
    request = next(filter(answering, upstream.chat_requests()))
    return {tool["function"]["name"] for tool in request.get("tools") or []}


@pytest.mark.parametrize("family", FAMILIES)
def test_toggling_a_category_gates_only_its_tools(builder, preset, attached_file, upstream, family):
    tools = FAMILIES[family]
    before = _offered_with_a_file(builder, upstream, preset, attached_file, "which berth is free?")
    assert tools <= before, f"not offered while on: {sorted(tools - before)}"

    _set_builtin_tools(builder, preset, {family: False})
    after_off = _offered_with_a_file(
        builder, upstream, preset, attached_file, "which berth is free without it?"
    )
    assert not tools & after_off, f"still offered once off: {sorted(tools & after_off)}"
    lost, gained = before - tools - after_off, after_off - before
    assert not lost and not gained, (
        f"other tools changed when off: lost {sorted(lost)}, gained {sorted(gained)}"
    )

    _set_builtin_tools(builder, preset, {family: True})
    after_on = _offered_with_a_file(
        builder, upstream, preset, attached_file, "which berth is free back on?"
    )
    assert after_on == before, (
        f"tools did not match after turning back on: missing {sorted(before - after_on)}, "
        f"extra {sorted(after_on - before)}"
    )


def test_turning_off_files_and_knowledge_gates_shared_file_tools(
    builder, preset, attached_file, upstream
):
    dropped = FAMILIES["files"] | FAMILIES["knowledge"] | SHARED_FILE_TOOLS
    before = _offered_with_a_file(builder, upstream, preset, attached_file, "read the berth note")
    assert SHARED_FILE_TOOLS <= before, (
        f"shared file tools not offered while on: {sorted(SHARED_FILE_TOOLS - before)}"
    )

    _set_builtin_tools(builder, preset, {"files": False, "knowledge": False})
    after_off = _offered_with_a_file(
        builder, upstream, preset, attached_file, "read the berth note with both off"
    )
    assert not dropped & after_off, f"still offered with both off: {sorted(dropped & after_off)}"
    lost, gained = before - dropped - after_off, after_off - before
    assert not lost and not gained, (
        f"other tools changed when both off: lost {sorted(lost)}, gained {sorted(gained)}"
    )

    _set_builtin_tools(builder, preset, {"files": True, "knowledge": True})
    after_on = _offered_with_a_file(
        builder, upstream, preset, attached_file, "read the berth note back on"
    )
    assert after_on == before, (
        f"tools did not match after turning both back on: missing {sorted(before - after_on)}, "
        f"extra {sorted(after_on - before)}"
    )


def test_toggling_visualizations_gates_the_drawing_tool_alone(
    builder, preset, attached_file, upstream
):
    before = _offered_with_a_file(builder, upstream, preset, attached_file, "draw the tide")
    assert "render_visualization" not in before, "Visualizations was offered before it was on"

    _set_builtin_tools(builder, preset, {"visualizations": True})
    after_on = _offered_with_a_file(builder, upstream, preset, attached_file, "draw the tide on")
    assert after_on - before == {"render_visualization"}, (
        f"turning Visualizations on offered {sorted(after_on - before)}"
    )
    assert not before - after_on, f"turning Visualizations on dropped {sorted(before - after_on)}"

    _set_builtin_tools(builder, preset, {"visualizations": False})
    after_off = _offered_with_a_file(builder, upstream, preset, attached_file, "draw the tide off")
    assert after_off == before, (
        f"turning Visualizations back off left differences: missing {sorted(before - after_off)}, "
        f"extra {sorted(after_off - before)}"
    )
