"""Journey: every built-in tool spec offered to the model is valid, self-consistent and truthful.

A fresh admin enables every built-in tool category on the instance (channels, user webhooks,
folder tasks, canvases, artifacts, subagents, programmatic tool calling, web search, image
generation, video generation, memory and visualizations), creates a workspace skill, uploads a
chat file and builds a knowledge base, then captures the live OpenAI `tools` payload across three
real chat requests: without attached knowledge, with attached knowledge (`list_knowledge`) and with
Tool Search deferring built-in tools (`search_tools` and `call_tool`).

Every tool named inside any built-in tool's description or nested parameter descriptions must
exist among Open WebUI's exposed built-in tools, so a renamed or removed tool cannot leave stale
cross-references behind. Every exposed tool spec must have a valid JSON Schema with declared
`required` parameters and resolvable `$ref` targets. Finally, scripted model tool calls exercise
the read and empty-query listing contracts live through the chat tool loop against real seeded
state.

Since 5180e81407 a built-in call carrying an argument the tool does not take, or a field its
nested object does not have, is refused with the arguments the tool takes, marked failed, and
nothing is made or changed; the reply still ends with the model's text. Before, the unknown
argument was dropped and the call ran (a note asked for with a `folder_id` was made outside any
folder).

Discriminates: passes on dev b0bc1f8e6 and PR #36042 (583f42bbc). In backend copies of 583f42bbc,
changing `view_file`'s docstring to name `search_deleted_files` fails the cross-reference test on
`view_file`; removing `search_knowledge_files` from `get_builtin_tools` fails the cross-reference
test on `view_file` and `display_file`; adding an undeclared `ghost_param` to
`get_current_timestamp`'s required parameters fails the schema test; and rejecting an empty query
in `search_knowledge_bases` fails the read-contract test. The refusal test passes on dev
d1afcc925 and fails on 5180e81407's parent (the note is made); in a backend copy of d1afcc925
whose `CalendarEventFields` ignores unknown fields it fails at the event (the title changes).
"""

from __future__ import annotations

import datetime
import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from harness import upstream as reply
from harness.automations import create as create_automation
from harness.automations import form as automation_form
from harness.calendar_api import NO_REMINDER, create_event, default_calendar_id, to_ns
from harness.channel_chat import serve_openai_images
from harness.chat import ask
from harness.chat_history import seed_chat
from harness.image_engines import IMAGES_CONFIG, save_image_settings
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.prompt_caching import ADMIN_CONFIG, CAPABILITIES
from harness.python_tools import EVERYONE_READS
from harness.skill_files import create as create_skill
from harness.skill_files import delete_skills_of, new_id, skill_md
from harness.tool_calls import offered_tool_specs, run_tool, without_hidden_calls
from harness.upstream import MOCK_MODEL_ID
from harness.video_providers import (
    VIDEOS_CONFIG,
    model_ref,
    save_video_settings,
    serve_video_api,
    video_connection,
    video_settings,
)
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS_CONFIG = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")

ALL_CAPABILITIES = {
    **CAPABILITIES,
    "video_generation": True,
}
ALL_FEATURES = {
    "memory": True,
    "web_search": True,
    "image_generation": True,
    "video_generation": True,
    "code_interpreter": True,
}

# Representative tools proving each config switch and capture mode actually exposed its family.
EXPECTED_MODE_ANCHORS = {
    "ask_user",
    "call_tool",
    "delegate_task",
    "execute_code",
    "generate_image",
    "generate_video",
    "get_current_timestamp",
    "list_automations",
    "list_calendars",
    "list_chat_files",
    "list_knowledge",
    "list_memories",
    "manage_artifact",
    "manage_canvas",
    "manage_model",
    "manage_note",
    "manage_tool",
    "notify",
    "render_visualization",
    "run_program",
    "search_channels",
    "search_chats",
    "search_knowledge_bases",
    "search_tasks",
    "search_tools",
    "search_users",
    "search_web",
    "send_message",
    "timer",
    "view_file",
    "view_skill",
    "write_todos",
}

TOOL_NAME_VERBS = (
    "add",
    "ask",
    "calculate",
    "call",
    "create",
    "delegate",
    "delete",
    "display",
    "edit",
    "execute",
    "fetch",
    "generate",
    "get",
    "glob",
    "grep",
    "kb",
    "kill",
    "list",
    "manage",
    "match",
    "move",
    "play",
    "query",
    "read",
    "remove",
    "render",
    "replace",
    "run",
    "search",
    "send",
    "update",
    "upload",
    "view",
    "write",
)

# Snake_case tokens preceded by a dot (e.g. "gmail.search_emails", asyncio.gather) are namespaced
# examples or methods, not bare built-in tool names.
CALL_SYNTAX_RE = re.compile(r"(?<![.\w/])([a-z][a-z0-9]*_[a-z0-9_]+)\s*\(")
VERB_TOKEN_RE = re.compile(rf"(?<![.\w/])((?:{'|'.join(TOOL_NAME_VERBS)})_[a-z][a-z0-9_]*)\b")
JSON_ACTION_RE = re.compile(r'"(?:action|op)"\s*:\s*"([a-z][a-z0-9_]*)"')
JSON_KEY_RE = re.compile(r'"([a-z][a-z0-9_]*)"\s*:')
TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# Prose-only non-tool snake_case identifiers that begin with a tool verb and are not declared in a
# tool's JSON schema or documented `{...}` payload examples.
NON_TOOL_IDENTIFIERS = {
    "match_length",  # grep_skill_files return field
    "replace_range",  # manage_note deprecated alias mentioned only in prose
}

SCHEMA_TYPE_KEYS = {"type", "$ref", "anyOf", "oneOf", "allOf", "enum"}


@dataclass
class ToolEnv:
    actor: object
    preset_id: str
    knowledge_preset_id: str
    knowledge_id: str
    knowledge_name: str
    knowledge_filename: str
    attached_file: dict


@pytest.fixture
def tool_env(admin, make_user, preserve, listener) -> Iterator[ToolEnv]:
    """An admin, configs, skill, chat file, knowledge base and presets exposing every built-in."""
    preserve(
        "admin_config",
        RETRIEVAL_CONFIG,
        IMAGES_CONFIG,
        VIDEOS_CONFIG,
        SUBAGENTS_CONFIG,
        CHAT_CONFIG,
    )
    with admin.client() as client:
        current_admin = client.get(ADMIN_CONFIG).json()
        saved_admin = client.post(
            ADMIN_CONFIG,
            json={
                **current_admin,
                "ENABLE_CHANNELS": True,
                "ENABLE_USER_WEBHOOKS": True,
                "ENABLE_TASKS": True,
                "ENABLE_CANVAS": True,
                "ENABLE_ARTIFACTS": True,
            },
        )
        assert saved_admin.status_code == 200, saved_admin.text

        save_web_settings(client, **serve_search_results(listener, []))
        save_image_settings(client, **serve_openai_images(listener))
        serve_video_api(listener)
        save_video_settings(
            client,
            video_settings(
                video_connection("studio", listener.base_url, models=("sora-2",)),
                default_model=model_ref("studio", "sora-2"),
            ),
        )

        current_sub = client.get(SUBAGENTS_CONFIG[0]).json()
        saved_sub = client.post(SUBAGENTS_CONFIG[1], json={**current_sub, "ENABLE_SUBAGENTS": True})
        assert saved_sub.status_code == 200, saved_sub.text

        current_chat = client.get(CHAT_CONFIG[0]).json()
        saved_chat = client.post(
            CHAT_CONFIG[1],
            json={
                **current_chat,
                "ENABLE_PROGRAMMATIC_TOOL_CALLING": True,
                "ENABLE_TOOL_SEARCH": False,
            },
        )
        assert saved_chat.status_code == 200, saved_chat.text

    actor = make_user(role="admin")
    tag = uuid.uuid4().hex[:8]
    skill_id = new_id("specs")
    create_skill(
        actor,
        {"SKILL.md": skill_md(skill_id, "Inspect harbour specs.")},
        skill_id=skill_id,
    )

    chat_filename = f"berth-{tag}.txt"
    kb_name = f"Harbour Manual {tag}"
    kb_filename = f"manual-{tag}.txt"
    preset_id = f"specs-all-{tag}"
    kb_preset_id = f"specs-kb-{tag}"

    with actor.client() as client, knowledge_base(client, kb_name, [EVERYONE_READS]) as kb_id:
        add_text_file(client, kb_id, kb_filename, "Berth 4 stays open during neap tides.\n")

        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (chat_filename, b"Pilot boat departs at 06:00.\n", "text/plain")},
        )
        assert uploaded.status_code == 200, uploaded.text
        attached_file = {"type": "file", "id": uploaded.json()["id"], "name": chat_filename}

        for model_id, knowledge in (
            (preset_id, []),
            (kb_preset_id, [{"type": "collection", "id": kb_id, "name": kb_name}]),
        ):
            form = {
                "id": model_id,
                "base_model_id": MOCK_MODEL_ID,
                "name": f"Tool Specs {model_id}",
                "meta": {
                    "capabilities": ALL_CAPABILITIES,
                    "builtinTools": {"visualizations": True},
                    "knowledge": knowledge,
                },
                "params": {"function_calling": "native"},
                "access_grants": [EVERYONE_READS],
            }
            created = client.post("/api/v1/models/create", json=form)
            assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()

        try:
            yield ToolEnv(
                actor=actor,
                preset_id=preset_id,
                knowledge_preset_id=kb_preset_id,
                knowledge_id=kb_id,
                knowledge_name=kb_name,
                knowledge_filename=kb_filename,
                attached_file=attached_file,
            )
        finally:
            for model_id in (preset_id, kb_preset_id):
                client.post("/api/v1/models/model/delete", json={"id": model_id})
            delete_skills_of(actor)


def _capture_all_live_specs(
    env: ToolEnv, admin, upstream
) -> tuple[dict[str, dict], list[tuple[str, str, dict]]]:
    """Capture live OpenAI function specs across direct, attached-KB and deferred modes."""
    captures: list[tuple[str, dict[str, dict]]] = []
    with env.actor.client() as client:
        direct = offered_tool_specs(
            client,
            upstream,
            model=env.preset_id,
            chat_files=[env.attached_file],
            features=ALL_FEATURES,
        )
        captures.append(("direct", direct))

        attached_kb = offered_tool_specs(
            client,
            upstream,
            model=env.knowledge_preset_id,
            chat_files=[env.attached_file],
            features=ALL_FEATURES,
        )
        captures.append(("attached_kb", attached_kb))

    with admin.client() as client:
        current_chat = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(
            CHAT_CONFIG[1],
            json={
                **current_chat,
                "ENABLE_TOOL_SEARCH": True,
                "TOOL_SEARCH_DEFER_THRESHOLD": 0,
                "TOOL_SEARCH_DEFER_BUILTIN_TOOLS": True,
                "TOOL_SEARCH_ALWAYS_LOADED": [],
            },
        )
        assert saved.status_code == 200, saved.text

    with env.actor.client() as client:
        deferred = offered_tool_specs(
            client,
            upstream,
            model=env.preset_id,
            chat_files=[env.attached_file],
            features=ALL_FEATURES,
        )
        captures.append(("deferred", deferred))

    merged: dict[str, dict] = {}
    records: list[tuple[str, str, dict]] = []
    for mode, specs in captures:
        for name, spec in specs.items():
            merged.setdefault(name, spec)
            records.append((mode, name, spec))

    missing = EXPECTED_MODE_ANCHORS - set(merged)
    assert not missing, f"expected built-in tools were not offered in any mode: {sorted(missing)}"
    return merged, records


def _collect_schema_descriptions_and_keys(
    node: object, path: str, descriptions: list[tuple[str, str]], keys: set[str]
) -> None:
    if isinstance(node, dict):
        description = node.get("description")
        if isinstance(description, str) and description:
            descriptions.append((f"{path}.description", description))
        enum_values = node.get("enum")
        if isinstance(enum_values, list):
            for value in enum_values:
                if isinstance(value, str):
                    keys.add(value)
        properties = node.get("properties")
        if isinstance(properties, dict):
            for prop_name, prop_schema in properties.items():
                keys.add(prop_name)
                _collect_schema_descriptions_and_keys(
                    prop_schema, f"{path}.properties.{prop_name}", descriptions, keys
                )
        for key in ("items", "additionalProperties"):
            if key in node:
                _collect_schema_descriptions_and_keys(
                    node[key], f"{path}.{key}", descriptions, keys
                )
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(node.get(key), list):
                for index, branch in enumerate(node[key]):
                    _collect_schema_descriptions_and_keys(
                        branch, f"{path}.{key}[{index}]", descriptions, keys
                    )
        defs = node.get("$defs")
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                _collect_schema_descriptions_and_keys(
                    def_schema, f"{path}.$defs.{def_name}", descriptions, keys
                )


def _iter_json_object_snippets(text: str) -> Iterator[str]:
    """Yield top-level `{...}` payload snippets documented inside a tool description."""
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = index
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                yield text[start : index + 1]


def _documented_payload_identifiers(descriptions: list[tuple[str, str]]) -> set[str]:
    """Extract operation action names and field keys from a tool's own `{...}` JSON examples."""
    identifiers: set[str] = set()
    for _, text in descriptions:
        for snippet in _iter_json_object_snippets(text):
            identifiers.update(JSON_ACTION_RE.findall(snippet))
            identifiers.update(JSON_KEY_RE.findall(snippet))
    return identifiers


def _referenced_tool_names(spec: dict) -> list[tuple[str, str]]:
    """Return `(location, referenced_name)` pairs found in a tool's prose and parameter docs."""
    name = spec.get("name", "<unnamed>")
    descriptions: list[tuple[str, str]] = []
    if isinstance(spec.get("description"), str):
        descriptions.append((f"{name}.description", spec["description"]))
    schema_keys: set[str] = set()
    _collect_schema_descriptions_and_keys(
        spec.get("parameters"), f"{name}.parameters", descriptions, schema_keys
    )

    payload_identifiers = _documented_payload_identifiers(descriptions)
    ignored_call = schema_keys | NON_TOOL_IDENTIFIERS
    ignored_verb = ignored_call | payload_identifiers
    found: list[tuple[str, str]] = []
    for location, text in descriptions:
        candidates = (set(CALL_SYNTAX_RE.findall(text)) - ignored_call) | (
            set(VERB_TOKEN_RE.findall(text)) - ignored_verb
        )
        for token in sorted(candidates):
            found.append((location, token))
    return found


def _validate_schema_node(node: dict, path: str, defs: dict[str, dict], issues: list[str]) -> None:
    ref = node.get("$ref")
    if isinstance(ref, str):
        prefix = "#/$defs/"
        if not ref.startswith(prefix) or ref.removeprefix(prefix) not in defs:
            issues.append(f"{path}: unresolved $ref {ref!r}")

    properties = node.get("properties")
    required = node.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            issues.append(f"{path}: required must be a list of strings, got {required!r}")
        elif not isinstance(properties, dict):
            issues.append(f"{path}: required {required!r} declared without properties")
        else:
            missing = [param for param in required if param not in properties]
            if missing:
                issues.append(f"{path}: required params missing from properties: {missing}")

    if isinstance(properties, dict):
        for prop_name, prop_schema in properties.items():
            prop_path = f"{path}.properties.{prop_name}"
            if not isinstance(prop_schema, dict):
                issues.append(f"{prop_path}: property schema is not a JSON object")
                continue
            if not (SCHEMA_TYPE_KEYS & set(prop_schema)):
                issues.append(f"{prop_path}: missing schema type ($ref/anyOf/type/enum)")
            _validate_schema_node(prop_schema, prop_path, defs, issues)

    if isinstance(node.get("items"), dict):
        _validate_schema_node(node["items"], f"{path}.items", defs, issues)
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(node.get(key), list):
            for index, branch in enumerate(node[key]):
                if isinstance(branch, dict):
                    _validate_schema_node(branch, f"{path}.{key}[{index}]", defs, issues)


def test_every_tool_named_in_a_builtin_tool_description_exists(tool_env, admin, upstream):
    merged, records = _capture_all_live_specs(tool_env, admin, upstream)
    exposed = set(merged)

    missing_refs: list[str] = []
    seen_references: set[str] = set()
    for mode, tool_name, spec in records:
        for location, ref_name in _referenced_tool_names(spec):
            seen_references.add(ref_name)
            if ref_name not in exposed:
                missing_refs.append(f"[{mode}] {tool_name} ({location}) references {ref_name!r}")

    assert seen_references, "no tool cross-references were extracted from any built-in tool spec"
    assert not missing_refs, (
        "built-in tool descriptions reference nonexistent tools:\n"
        + "\n".join(sorted(set(missing_refs)))
    )


def test_every_builtin_tool_spec_has_a_valid_schema_and_declared_required_params(
    tool_env, admin, upstream
):
    _, records = _capture_all_live_specs(tool_env, admin, upstream)
    assert records, "no built-in tool specs were captured"

    issues: list[str] = []
    for mode, tool_name, spec in records:
        prefix = f"[{mode}] {tool_name}"
        if not isinstance(tool_name, str) or not TOOL_NAME_RE.match(tool_name):
            issues.append(f"{prefix}: invalid tool name")
        description = spec.get("description")
        if not isinstance(description, str) or not description.strip():
            issues.append(f"{prefix}: missing or empty description")
        parameters = spec.get("parameters")
        if not isinstance(parameters, dict):
            issues.append(f"{prefix}: parameters is not a JSON object")
            continue
        if parameters.get("type") != "object":
            issues.append(
                f"{prefix}: parameters.type is {parameters.get('type')!r}, expected 'object'"
            )
        if not isinstance(parameters.get("properties"), dict):
            issues.append(f"{prefix}: parameters.properties is missing or not an object")
            continue
        defs = parameters.get("$defs") if isinstance(parameters.get("$defs"), dict) else {}
        for def_name, def_schema in defs.items():
            if isinstance(def_schema, dict):
                _validate_schema_node(
                    def_schema, f"{prefix}.parameters.$defs.{def_name}", defs, issues
                )
        _validate_schema_node(parameters, f"{prefix}.parameters", defs, issues)

    assert not issues, "built-in tool schema violations:\n" + "\n".join(issues)


def _parsed(result: str) -> dict:
    try:
        return json.loads(result)
    except ValueError:
        return {"error": result}


@pytest.mark.regression
def test_a_builtin_call_outside_its_spec_is_refused_and_changes_nothing(make_user, upstream):
    account = make_user()
    tag = uuid.uuid4().hex[:8]
    filed_title, plain_title = f"Filed log {tag}", f"Plain log {tag}"
    start = datetime.datetime(2030, 6, 15, 10, 0, tzinfo=datetime.timezone.utc)

    with account.client() as client:
        kept = client.post(
            "/api/v1/notes/create",
            json={"title": f"Kept {tag}", "data": {"content": {"md": "Berths."}}},
        )
        assert kept.status_code == 200, kept.text
        event = create_event(
            client,
            default_calendar_id(client),
            title=f"Pier check {tag}",
            start_at=to_ns(start),
            end_at=to_ns(start + datetime.timedelta(hours=1)),
            **NO_REMINDER,
        )
        assert event.status_code == 200, event.text

        prompt = f"file a note in my folder ({tag})"
        answering = reply.answering(prompt)
        upstream.queue(
            reply.tool_call(
                "manage_note",
                {"method": "create", "title": filed_title, "content": "Tides.", "folder_id": tag},
                match=answering,
            ),
            reply.text("That folder is out of my reach.", match=answering),
        )
        _, message = ask(client, prompt)
        [*_, follow_up] = [body for body in upstream.chat_requests() if answering(body)]
        [refusal] = [
            _parsed(entry["content"])
            for entry in reply.conversation(follow_up)
            if entry["role"] == "tool"
        ]
        assert set(refusal) == {"error"}, f"a note was made with an argument it lacks: {refusal}"
        named = [word for word in ("folder_id", "title", "content") if word in refusal["error"]]
        assert len(named) == 3, (
            f"the model was not told which argument is wrong and which it may use: {refusal}"
        )
        [shown] = [
            item
            for item in without_hidden_calls(message["output"])
            if item["type"] == "function_call"
        ]
        assert shown["status"] == "failed", f"the refused call shows as {shown['status']}"
        assert message["content"].endswith("That folder is out of my reach."), message["content"]

        renamed = _parsed(
            run_tool(
                client,
                upstream,
                "manage_note",
                {"method": "rename", "note_id": kept.json()["id"], "title": "Renamed"},
            )
        )
        assert "error" in renamed and "status" not in renamed, (
            f"a method manage_note lacks was not refused: {renamed}"
        )
        kept_title = client.get(f"/api/v1/notes/{kept.json()['id']}").json()["title"]
        assert kept_title == f"Kept {tag}", f"a refused call renamed the note to {kept_title!r}"

        recoloured = _parsed(
            run_tool(
                client,
                upstream,
                "manage_calendar_event",
                {
                    "method": "update",
                    "id": event.json()["id"],
                    "event": {"title": "Moved", "colour": "red"},
                },
            )
        )
        assert set(recoloured) == {"error"} and "colour" in recoloured["error"], (
            f"an event field the tool lacks was not refused: {recoloured}"
        )
        stored_event = client.get(f"/api/v1/calendars/events/{event.json()['id']}").json()
        assert stored_event["title"] == f"Pier check {tag}", "a refused update changed the event"

        created = _parsed(
            run_tool(
                client,
                upstream,
                "manage_note",
                {"method": "create", "title": plain_title, "content": "Tides."},
            )
        )
        assert created.get("status") == "success", created
        titles = {note["title"] for note in client.get("/api/v1/notes/").json()}
    assert plain_title in titles and filed_title not in titles, (
        f"a refused create still made a note, or the plain one is missing: {sorted(titles)}"
    )


def test_builtin_tools_honor_documented_empty_query_and_read_contracts(tool_env, upstream):
    actor = tool_env.actor
    tag = uuid.uuid4().hex[:8]
    memory_text = f"Prefers morning ferry crossings ({tag})"
    memory_path = f"travel/ferry-{tag}"
    task_title = f"Check harbour buoys {tag}"

    with actor.client() as client:
        added_memory = client.post(
            "/api/v1/memories/add",
            json={"content": memory_text, "type": "user", "path": memory_path},
        )
        assert added_memory.status_code == 200, added_memory.text

        created_folder = client.post("/api/v1/folders/", json={"name": f"Harbour {tag}"})
        assert created_folder.status_code == 200, created_folder.text
        folder_id = created_folder.json()["id"]

        created_task = client.post(
            "/api/v1/tasks/create",
            json={"folder_id": folder_id, "title": task_title},
        )
        assert created_task.status_code == 200, created_task.text

        earlier_chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": f"earlier harbour check {tag}"},
                {"role": "assistant", "content": "noted"},
            ],
        )

        calendar_id = default_calendar_id(client)
        event_title = f"Harbour inspection {tag}"
        event_start = datetime.datetime(2026, 6, 15, 10, 0, tzinfo=datetime.timezone.utc)
        created_event = create_event(
            client,
            calendar_id,
            title=event_title,
            start_at=to_ns(event_start),
            end_at=to_ns(event_start + datetime.timedelta(hours=1)),
            **NO_REMINDER,
        )
        assert created_event.status_code == 200, created_event.text

        automation = create_automation(
            client, automation_form("Check tides", name=f"Tide watch {tag}")
        )

        def call(tool: str, arguments: dict, *, model: str = tool_env.preset_id):
            raw = run_tool(
                client,
                upstream,
                tool,
                arguments,
                model=model,
                chat_files=[tool_env.attached_file],
                features=ALL_FEATURES,
            )
            return json.loads(raw)

        # Documented empty-query listing contracts return lists containing the seeded items.
        kbs = call("search_knowledge_bases", {"query": ""})
        assert isinstance(kbs, list), f"search_knowledge_bases(query='') returned {kbs!r}"
        assert any(item.get("id") == tool_env.knowledge_id for item in kbs), kbs

        kb_files = call("search_knowledge_files", {"query": ""})
        assert isinstance(kb_files, list), f"search_knowledge_files(query='') returned {kb_files!r}"
        assert any(item.get("filename") == tool_env.knowledge_filename for item in kb_files), (
            kb_files
        )

        tasks = call("search_tasks", {"query": ""})
        assert isinstance(tasks, list), f"search_tasks(query='') returned {tasks!r}"
        assert any(item.get("title") == task_title for item in tasks), tasks

        chats = call("search_chats", {"query": ""})
        assert isinstance(chats, list), f"search_chats(query='') returned {chats!r}"
        assert any(item.get("id") == earlier_chat_id for item in chats), chats

        memories = call("search_memories", {"query": ""})
        assert isinstance(memories, list), f"search_memories(query='') returned {memories!r}"
        assert any(memory_text in item.get("content", "") for item in memories), memories

        events = call("search_calendar_events", {"query": ""})
        assert isinstance(events, dict) and isinstance(events.get("events"), list), (
            f"search_calendar_events(query='') returned {events!r}"
        )
        assert any(item.get("title") == event_title for item in events["events"]), events

        # Timestamp and read/list tools return structured valid JSON without errors.
        ts = call("get_current_timestamp", {"days_ago": 1})
        assert isinstance(ts, dict) and "error" not in ts, ts
        assert isinstance(ts.get("current_timestamp"), int), ts
        assert isinstance(ts.get("calculated_timestamp"), int), ts
        assert ts["current_timestamp"] - ts["calculated_timestamp"] == 86400, ts
        datetime.datetime.fromisoformat(ts["current_iso"])
        datetime.datetime.fromisoformat(ts["calculated_iso"])

        calendars = call("list_calendars", {})
        assert isinstance(calendars, dict) and isinstance(calendars.get("calendars"), list), (
            f"list_calendars() returned {calendars!r}"
        )
        assert any(item.get("id") == calendar_id for item in calendars["calendars"]), calendars

        all_memories = call("list_memories", {})
        assert isinstance(all_memories, list), f"list_memories() returned {all_memories!r}"
        assert any(memory_text in item.get("content", "") for item in all_memories), all_memories

        paths = call("list_memory_paths", {})
        assert not (isinstance(paths, dict) and "error" in paths), paths
        assert memory_path in json.dumps(paths), paths

        automations = call("list_automations", {})
        assert isinstance(automations, dict) and isinstance(automations.get("automations"), list), (
            f"list_automations() returned {automations!r}"
        )
        assert any(item.get("id") == automation["id"] for item in automations["automations"]), (
            automations
        )

        chat_files = call("list_chat_files", {})
        assert isinstance(chat_files, list), f"list_chat_files() returned {chat_files!r}"
        assert any(item.get("id") == tool_env.attached_file["id"] for item in chat_files), (
            chat_files
        )

        listed_kb = call("list_knowledge", {}, model=tool_env.knowledge_preset_id)
        assert isinstance(listed_kb, dict) and "error" not in listed_kb, listed_kb
        assert any(
            item.get("id") == tool_env.knowledge_id for item in listed_kb.get("knowledge_bases", [])
        ), listed_kb
