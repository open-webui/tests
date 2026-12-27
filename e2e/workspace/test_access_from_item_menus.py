"""Journey: the Access entry in a workspace item's "..." menu shares the item from its list.

The entry opens an Access dialog that loads the item's grants and saves every change at once with
a "Saved" toast. For a skill an owner adds a person at Read, and the server then lets them read it
and refuses their update; raising the row to Write lets them update it, and the row's X takes both
away again. For a tool the same goes through a group. For a note the owner shares from the Notes
list and the person opens it over the API until the X removes them; a person given write access
to a note is not offered Access in its menu. A model, a knowledge base and a prompt go the same
way as the skill from their own lists: Read lets the person read it but not change it, Write lets
them change it and the row's X takes both away. Visibility offers Public only to an account with
the public sharing permission for that kind: without it the choice is missing, with it the skill
becomes readable by an unrelated account. A reader of a skill or tool has no menu on the row, and
a writer is offered Access.

Discriminates: passes on the dev 206bf9723 build; in a frontend copy the skill and note dialogs
saving nothing turn the skill test (the person still cannot read it), the note test and the public
test red (nothing is stored); Tools.svelte passing no accessHandler turns the tool test and the
tools case of the reader test red (no Access entry); Notes.svelte offering Access to every note
turns the write-access note test red (the entry is shown); sharePublic always true turns the
no-public test red (Public is offered); Skills.svelte showing the menu to every row turns the
skills case of the reader test red (a reader has a menu).
On dev 3b8205505, in a frontend copy, the Models and Knowledge lists passing no accessHandler turn
the models and knowledge cases of the model, knowledge base or prompt test red (no Access entry),
and a prompt Access dialog that saves nothing turns its prompts case red.
"""

from __future__ import annotations

import uuid
from typing import Callable, Iterator, NamedTuple

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import make_group
from harness.actors import Actor
from harness.upstream import MOCK_MODEL_ID
from utils.access_control import access_row, remove_access
from utils.member_picker import pick_member
from utils.notes_page import note_row, open_row_menu
from utils.workspace_list import item_row

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TOOL_SOURCE = 'class Tools:\n    async def ping(self) -> str:\n        return "pong"\n'
SKILLS_WORKSPACE = {"workspace": {"skills": True}}
WORKSPACE_USER = {"workspace": {"skills": True, "tools": True}}


def _unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:6]}"


@pytest.fixture
def owner(make_user) -> Iterator[Actor]:
    """A fresh admin; its skills, tools and notes are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for skill in client.get("/api/v1/skills/").json():
            if skill["user_id"] == account.id:
                client.delete(f"/api/v1/skills/id/{skill['id']}/delete")
        for tool in client.get("/api/v1/tools/").json():
            if tool["user_id"] == account.id:
                client.delete(f"/api/v1/tools/id/{tool['id']}/delete")
        for note in client.get("/api/v1/notes/").json():
            if note["user_id"] == account.id:
                client.delete(f"/api/v1/notes/{note['id']}/delete")


@pytest.fixture
def group_name_of(admin) -> Iterator[Callable[..., tuple[str, str]]]:
    """`group_name_of(*members)` is a new group's (id, name); the groups are deleted afterwards."""
    made: list[str] = []

    def create(*members: Actor) -> tuple[str, str]:
        group_id = make_group(admin, list(members), permissions=WORKSPACE_USER)
        made.append(group_id)
        with admin.client() as client:
            name = client.get(f"/api/v1/groups/id/{group_id}").json()["name"]
        return group_id, name

    yield create
    with admin.client() as client:
        for group_id in made:
            client.delete(f"/api/v1/groups/id/{group_id}/delete")


def _new_skill(account: Actor, instructions: str = "Tie a bowline.") -> dict:
    skill = {"id": f"menu-skill-{uuid.uuid4().hex[:8]}", "name": _unique("Menu skill")}
    with account.client() as client:
        created = client.post(
            "/api/v1/skills/create",
            json={**skill, "description": "knots", "content": instructions, "meta": {}},
        )
    assert created.status_code == 200, created.text
    return skill


def _new_tool(account: Actor) -> dict:
    tool = {"id": f"menu_tool_{uuid.uuid4().hex[:8]}", "name": _unique("Menu tool")}
    with account.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={**tool, "content": TOOL_SOURCE, "meta": {"description": "pings"}},
        )
    assert created.status_code == 200, created.text
    return tool


def _new_note(account: Actor, title: str) -> str:
    with account.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": title, "data": {"content": {"md": "agenda"}}, "access_grants": []},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _status(account: Actor, method: str, path: str, body: dict | None = None) -> int:
    with account.client() as client:
        return client.request(method, path, json=body).status_code


def _read_skill(account: Actor, skill: dict) -> int:
    return _status(account, "GET", f"/api/v1/skills/id/{skill['id']}")


def _update_skill(account: Actor, skill: dict, instructions: str) -> int:
    body = {**skill, "content": instructions, "meta": {}}
    return _status(account, "POST", f"/api/v1/skills/id/{skill['id']}/update", body)


def _read_tool(account: Actor, tool: dict) -> int:
    return _status(account, "GET", f"/api/v1/tools/id/{tool['id']}")


def _update_tool(account: Actor, tool: dict, source: str) -> int:
    body = {**tool, "content": source, "meta": {"description": "pings"}}
    return _status(account, "POST", f"/api/v1/tools/id/{tool['id']}/update", body)


def _read_note(account: Actor, note_id: str) -> int:
    return _status(account, "GET", f"/api/v1/notes/{note_id}")


def _list_row(page: Page, section: str, name: str) -> Locator:
    page.get_by_role("textbox", name=f"Search {section.title()}").fill(name)
    row = item_row(page, name)
    expect(row).to_be_visible()
    return row


def _searched_row(page: Page, section: str, name: str) -> Locator:
    """The item's row once the list searched by `name` has loaded."""

    def is_search(response) -> bool:
        return f"/api/v1/{section}/" in response.url and "query=" in response.url

    # the list reloads when the search answers, which closes a menu opened before that
    with page.expect_response(is_search):
        page.get_by_role("textbox", name=f"Search {section.title()}").fill(name)
    row = item_row(page, name)
    expect(row).to_be_visible()
    return row


def _open_row_menu(row: Locator, trigger: str) -> None:
    row.hover()
    row.get_by_role("button", name=trigger, exact=not trigger.endswith(":")).last.click()


def _open_access(page: Page, row: Locator, trigger: str) -> Locator:
    _open_row_menu(row, trigger)
    page.get_by_role("menuitem", name="Access", exact=True).click()
    dialog = page.get_by_role("dialog").filter(has_text="Access Control")
    expect(dialog).to_be_visible()
    return dialog


def _note_row(page: Page, title: str) -> Locator:
    row = note_row(page, title)
    expect(row).to_be_visible()
    return row


def _is_access_save(response) -> bool:
    return response.request.method == "POST" and response.url.endswith("/access/update")


def _save_access(page: Page, dialog: Locator, action: Callable[[], None]) -> None:
    # an earlier "Saved" toast stays visible for seconds, so wait for this save response too
    with page.expect_response(_is_access_save) as saved:
        action()
    assert saved.value.status == 200, f"access save failed with {saved.value.status}"
    expect(dialog.locator("[aria-busy='true']")).to_have_count(0)
    expect(page.get_by_role("status").get_by_text("Saved", exact=True).last).to_be_visible()


def _add_access(page: Page, dialog: Locator, name: str) -> None:
    dialog.get_by_role("button", name="Add Access").click()
    picker = page.get_by_role("dialog").filter(has_text="Add Access").last
    picker.get_by_placeholder("Search").fill(name)
    pick_member(picker, name)
    _save_access(page, dialog, lambda: picker.get_by_role("button", name="Add", exact=True).click())
    expect(dialog.get_by_text(name)).to_be_visible()


def _set_level(page: Page, dialog: Locator, name: str, level: str) -> None:
    _save_access(
        page, dialog, lambda: access_row(dialog, name).get_by_role("combobox").select_option(level)
    )


def _remove_row(page: Page, dialog: Locator, name: str) -> None:
    _save_access(page, dialog, lambda: remove_access(dialog, name))
    expect(dialog.get_by_text("No access grants. Private to you.")).to_be_visible()


def _choose_visibility(page: Page, dialog: Locator, option: str) -> None:
    dialog.get_by_role("button", name="Visibility").click()
    _save_access(page, dialog, lambda: page.get_by_role("menuitemradio", name=option).click())


def test_a_skill_shared_from_its_menu_is_readable_then_writable_then_withdrawn(
    page_for, owner, make_user
):
    person = make_user()
    skill = _new_skill(owner)
    page = page_for(owner, path="/workspace/skills")
    assert _read_skill(person, skill) != 200

    dialog = _open_access(page, _list_row(page, "skills", skill["name"]), "More")
    _add_access(page, dialog, person.name)
    expect(dialog.get_by_role("combobox", name="Access level")).to_have_value("read")
    assert _read_skill(person, skill) == 200
    assert _update_skill(person, skill, "Tie a reef knot.") in (401, 403, 404)

    _set_level(page, dialog, person.name, "write")
    assert _update_skill(person, skill, "Tie a sheet bend.") == 200
    with owner.client() as client:
        stored = client.get(f"/api/v1/skills/id/{skill['id']}").json()
    assert stored["content"] == "Tie a sheet bend."

    _remove_row(page, dialog, person.name)
    assert _read_skill(person, skill) != 200
    assert _update_skill(person, skill, "Tie a clove hitch.") != 200


def test_a_tool_shared_with_a_group_from_its_menu_reaches_the_member(
    page_for, owner, make_user, group_name_of
):
    member = make_user()
    _, group_name = group_name_of(member)
    tool = _new_tool(owner)
    page = page_for(owner, path="/workspace/tools")
    assert _read_tool(member, tool) != 200

    dialog = _open_access(page, _list_row(page, "tools", tool["name"]), "More")
    _add_access(page, dialog, group_name)
    assert _read_tool(member, tool) == 200
    assert _update_tool(member, tool, TOOL_SOURCE + "\n# edited") != 200

    _set_level(page, dialog, group_name, "write")
    assert _update_tool(member, tool, TOOL_SOURCE + "\n# edited") == 200

    _remove_row(page, dialog, group_name)
    assert _read_tool(member, tool) != 200
    assert _update_tool(member, tool, TOOL_SOURCE + "\n# again") != 200


class Shared(NamedTuple):
    """A kind of workspace item: its list, the label of its row menu and how the API handles it."""

    section: str
    trigger: str
    create: Callable[[Actor], dict]
    read: Callable[[Actor, dict], int]
    update: Callable[[Actor, dict, str], int]
    stored_text: Callable[[Actor, dict], str]
    delete: Callable[[Actor, dict], None]


def _created(account: Actor, path: str, form: dict) -> dict:
    with account.client() as client:
        created = client.post(path, json=form)
    assert created.status_code == 200, created.text
    return created.json()


def _fetched(account: Actor, path: str, **params) -> dict:
    with account.client() as client:
        fetched = client.get(path, params=params)
    assert fetched.status_code == 200, fetched.text
    return fetched.json()


def _model_form(item: dict, description: str) -> dict:
    meta = {"description": description}
    return {**item, "base_model_id": MOCK_MODEL_ID, "meta": meta, "params": {}}


def _new_model(account: Actor) -> dict:
    item = {"id": f"menu-model-{uuid.uuid4().hex[:8]}", "name": _unique("Menu model")}
    _created(account, "/api/v1/models/create", {**_model_form(item, "tides"), "access_grants": []})
    return item


def _new_knowledge(account: Actor) -> dict:
    name = _unique("Menu knowledge")
    form = {"name": name, "description": "charts", "access_grants": []}
    return {"id": _created(account, "/api/v1/knowledge/create", form)["id"], "name": name}


def _new_prompt(account: Actor) -> dict:
    suffix = uuid.uuid4().hex[:6]
    item = {"command": f"menu-{suffix}", "name": f"Menu prompt {suffix}"}
    form = {**item, "content": "Plot a course.", "access_grants": []}
    return {**item, "id": _created(account, "/api/v1/prompts/create", form)["id"]}


MODELS = Shared(
    section="models",
    trigger="More:",
    create=_new_model,
    read=lambda account, item: _status(account, "GET", f"/api/v1/models/model?id={item['id']}"),
    update=lambda account, item, text: _status(
        account, "POST", "/api/v1/models/model/update", _model_form(item, text)
    ),
    stored_text=lambda account, item: _fetched(account, "/api/v1/models/model", id=item["id"])[
        "meta"
    ]["description"],
    delete=lambda account, item: _status(
        account, "POST", "/api/v1/models/model/delete", {"id": item["id"]}
    ),
)
KNOWLEDGE = Shared(
    section="knowledge",
    trigger="More",
    create=_new_knowledge,
    read=lambda account, item: _status(account, "GET", f"/api/v1/knowledge/{item['id']}"),
    update=lambda account, item, text: _status(
        account,
        "POST",
        f"/api/v1/knowledge/{item['id']}/update",
        {"name": item["name"], "description": text},
    ),
    stored_text=lambda account, item: _fetched(account, f"/api/v1/knowledge/{item['id']}")[
        "description"
    ],
    delete=lambda account, item: _status(
        account, "DELETE", f"/api/v1/knowledge/{item['id']}/delete"
    ),
)
PROMPTS = Shared(
    section="prompts",
    trigger="More",
    create=_new_prompt,
    read=lambda account, item: _status(account, "GET", f"/api/v1/prompts/id/{item['id']}"),
    update=lambda account, item, text: _status(
        account,
        "POST",
        f"/api/v1/prompts/id/{item['id']}/update",
        {"command": item["command"], "name": item["name"], "content": text},
    ),
    stored_text=lambda account, item: _fetched(account, f"/api/v1/prompts/id/{item['id']}")[
        "content"
    ],
    delete=lambda account, item: _status(
        account, "DELETE", f"/api/v1/prompts/id/{item['id']}/delete"
    ),
)


@pytest.mark.parametrize("kind", [MODELS, KNOWLEDGE, PROMPTS], ids=lambda kind: kind.section)
def test_a_model_knowledge_base_or_prompt_shared_from_its_menu_is_readable_then_writable(
    page_for, owner, make_user, kind
):
    person = make_user()
    item = kind.create(owner)
    try:
        page = page_for(owner, path=f"/workspace/{kind.section}")
        assert kind.read(person, item) != 200

        dialog = _open_access(page, _searched_row(page, kind.section, item["name"]), kind.trigger)
        _add_access(page, dialog, person.name)
        expect(dialog.get_by_role("combobox", name="Access level")).to_have_value("read")
        assert kind.read(person, item) == 200, "a Read grant from the menu did not let them read"
        assert kind.update(person, item, "Steer north.") != 200, "a reader could change it"

        _set_level(page, dialog, person.name, "write")
        assert kind.update(person, item, "Steer east.") == 200, "a writer could not change it"
        assert kind.stored_text(owner, item) == "Steer east."

        _remove_row(page, dialog, person.name)
        assert kind.read(person, item) != 200, "removing the row left the person reading it"
        assert kind.update(person, item, "Steer west.") != 200
    finally:
        kind.delete(owner, item)


def test_a_note_shared_from_the_notes_list_opens_for_the_person_until_removed(
    page_for, make_user, admin
):
    sharer = make_user()
    make_group(admin, [sharer], {"sharing": {"notes": True}})
    person = make_user()
    title = _unique("Agenda")
    note_id = _new_note(sharer, title)
    page = page_for(sharer, path="/notes")
    assert _read_note(person, note_id) != 200

    open_row_menu(page, _note_row(page, title)).get_by_role(
        "menuitem", name="Access", exact=True
    ).click()
    dialog = page.get_by_role("dialog").filter(has_text="Access Control")
    expect(dialog).to_be_visible()
    _add_access(page, dialog, person.name)
    assert _read_note(person, note_id) == 200

    _remove_row(page, dialog, person.name)
    assert _read_note(person, note_id) != 200


def test_a_person_with_write_access_to_a_note_is_not_offered_access_in_its_menu(
    page_for, make_user
):
    author, writer = make_user(), make_user()
    title = _unique("Shared draft")
    note_id = _new_note(author, title)
    with author.client() as client:
        shared = client.post(
            f"/api/v1/notes/{note_id}/access/update",
            json={
                "access_grants": [
                    {"principal_type": "user", "principal_id": writer.id, "permission": "read"},
                    {"principal_type": "user", "principal_id": writer.id, "permission": "write"},
                ]
            },
        )
    assert shared.status_code == 200, shared.text
    page = page_for(writer, path="/notes")

    menu = open_row_menu(page, _note_row(page, title))

    expect(menu.get_by_role("menuitem", name="Delete", exact=True)).to_be_visible()
    expect(menu.get_by_role("menuitem", name="Access", exact=True)).to_have_count(0)


def test_without_the_public_sharing_permission_visibility_has_no_public_choice(
    page_for, make_user, admin
):
    sharer = make_user()
    make_group(admin, [sharer], {**SKILLS_WORKSPACE, "sharing": {"skills": True}})
    skill = _new_skill(sharer)
    page = page_for(sharer, path="/workspace/skills")

    dialog = _open_access(page, _list_row(page, "skills", skill["name"]), "More")

    dialog.get_by_role("button", name="Visibility").click()
    expect(page.get_by_role("menuitemradio", name="Private")).to_be_visible()
    expect(page.get_by_role("menuitemradio", name="Public")).to_have_count(0)
    with sharer.client() as client:
        client.delete(f"/api/v1/skills/id/{skill['id']}/delete")


def test_with_the_public_sharing_permission_a_skill_made_public_reaches_anyone(
    page_for, make_user, admin
):
    sharer, stranger = make_user(), make_user()
    make_group(
        admin, [sharer], {**SKILLS_WORKSPACE, "sharing": {"skills": True, "public_skills": True}}
    )
    skill = _new_skill(sharer)
    page = page_for(sharer, path="/workspace/skills")
    assert _read_skill(stranger, skill) != 200

    try:
        dialog = _open_access(page, _list_row(page, "skills", skill["name"]), "More")
        _choose_visibility(page, dialog, "Public")
        assert _read_skill(stranger, skill) == 200

        _choose_visibility(page, dialog, "Private")
        assert _read_skill(stranger, skill) != 200
    finally:
        with sharer.client() as client:
            client.delete(f"/api/v1/skills/id/{skill['id']}/delete")


@pytest.mark.parametrize(
    ("section", "trigger", "made"),
    [("skills", "More", _new_skill), ("tools", "More", _new_tool)],
)
def test_a_reader_has_no_menu_and_a_writer_is_offered_access(
    page_for, owner, make_user, admin, section, trigger, made
):
    reader, writer = make_user(), make_user()
    make_group(admin, [reader, writer], WORKSPACE_USER)
    item = made(owner)
    grants = [
        {"principal_type": "user", "principal_id": reader.id, "permission": "read"},
        {"principal_type": "user", "principal_id": writer.id, "permission": "read"},
        {"principal_type": "user", "principal_id": writer.id, "permission": "write"},
    ]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/{section}/id/{item['id']}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text

    reader_page = page_for(reader, path=f"/workspace/{section}")
    reader_row = _list_row(reader_page, section, item["name"])
    reader_row.hover()
    expect(
        reader_row.get_by_role("button", name=trigger, exact=not trigger.endswith(":"))
    ).to_have_count(0)

    writer_page = page_for(writer, path=f"/workspace/{section}")
    _open_row_menu(_list_row(writer_page, section, item["name"]), trigger)
    expect(writer_page.get_by_role("menuitem", name="Clone", exact=True)).to_be_visible()
    expect(writer_page.get_by_role("menuitem", name="Access", exact=True)).to_be_visible()
