"""Journey: tasks filed in folders, through the API.

Tasks (Admin Settings > Features > Tasks, `ENABLE_TASKS`, off by default) live in chat folders and
need Folders too. A task gets the folder's next number and starts in its first to-do status. Its
title, status, priority, assignee, due date and description change in place, and edits by someone
other than the creator are kept as its history with the names of the statuses, people and folders
at the time. Who may read or edit a task follows its folder: the owner and members of a folder
shared for writing edit, members shared for reading only read, everyone else gets a 404 and finds
nothing of it in the lists, counts and tag counts. Only the creator, the folder owner and admins
delete one. Tasks are assigned to people who can edit the folder; whoever loses that access stops
being the assignee. A folder may bring its own statuses; removing one moves its tasks to one that
is left. Tags are shared across the folder. Chats can be started from a task in its folder and are
listed on it; deleting the task keeps them, unlinked. Deleting a folder deletes its tasks.
Twin of the browser journeys in e2e/tasks/test_tasks.py.

The model's task tools find, create and change tasks with the same rights as the person, and are
offered only with Tasks on. Since 5180e81407 (v0.14.1) the search also finds tasks by who holds
them: the name or email of someone who can edit the folder, "me", or "none" for unassigned ones. A
name needs a folder, given or the chat's own. A person who cannot edit it, a name two people share
and an unknown status get an error instead of tasks, and a stranger gets the same answer about a
member of the folder as about a made-up person.

Known bug (dev 1e898a3fa5, from 5180e81407): the search refuses the name or email of an archived
assignee, though their tasks stay theirs and the folder's Assignee filter shows them
(`test_the_model_finds_the_tasks_an_archived_assignee_still_holds`, open-webui/open-webui#36612,
fix PR #36633). The same test checks that the model still cannot assign an archived person a task.

Known bug (dev 22fbeabe5, from 7de92922f): losing write access through a group leaves the person
assigned, whether they are removed from the group, the group is deleted or moved under another
parent, or a SCIM directory or an SSO sign-in drops them from it
(`test_an_assignee_who_loses_access_is_no_longer_assigned` and
`test_an_assignee_the_directory_drops_from_the_group_is_no_longer_assigned`, issue #35707).

Creating or updating a task refuses assigning an archived or pending user, moving a task clears an
archived assignee and editing other fields keeps an existing archived assignee unchanged (issue
#36241, PR #36261, commit f85ff4fb7). An archived assignee stays on their tasks, marked with
`archived_at` in the folder's task list, which the Tasks view builds its Assignee filter and board
columns from. The folder's tasks filter to them and a teammate can take their tasks over, while the
assignee picker never offers them (issue #36271, e4a0054f7).

Discriminates: journey, no fix. On dev 22fbeabe5 everything else passes, three runs in a row. In
one backend copy: task access always granted turned the access, comments, move and model tool tests
red; the Tasks switch never checked turned the switch test red; a folder delete keeping its tasks
turned both folder delete cases red; assignees never cleared on a share change turned the share and
folder move cases red; edits never written to the history turned the history test red. The archived
and pending assignee test passes with f85ff4fb7 (#36261) and fails on dev 812bb3864 (archived or
pending users can be assigned and moving a task keeps an archived assignee). The archived assignee
test passes on dev 40dfd56cc and fails on 378c08e8d, the commit before e4a0054f7 (the task list
does not mark the archived assignee). Both search by person tests pass on dev 1e898a3fa5 and fail
with the search part of 5180e81407 undone (a name is ignored and every task is listed); a folder
name that also finds folders the caller cannot open turned the stranger check red. The archived
assignee search test fails on dev 1e898a3fa5 and passes with #36633; with either of that fix's two
assign refusals removed, its create or update check turns red.
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from harness.access import grant, make_group
from harness.actors import Actor, admin_of, create_user
from harness.comments import comment, switch_comments, thread
from harness.oidc_provider import (
    group_named,
    oauth_settings,
    session_user,
    shared_provider,
    sign_in,
    sso_env,
)
from harness.scim import PATCH_SCHEMA, SCIM_ENV, scim_client
from harness.tool_calls import offered_tools, run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

TASKS = "/api/v1/tasks"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
PERMISSIONS = "/api/v1/users/default/permissions"
INBOX = "/api/v1/notifications/inbox"
FOLDER_SHARING = {"sharing": {"folders": True}}
REFUSED = (401, 403, 404)


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _set_config(admin: Actor, **values) -> dict:
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        saved = _ok(client.post(ADMIN_CONFIG, json={**current, **values}))
    for key, value in values.items():
        assert saved[key] == value, f"the admin setting {key} did not take: {saved}"
    return saved


@pytest.fixture
def tasks_on(admin, preserve):
    preserve("admin_config")
    _set_config(admin, ENABLE_TASKS=True, ENABLE_FOLDERS=True)


@pytest.fixture
def crew(admin, make_user, tasks_on):
    """A folder owner allowed to share folders, a reading and a writing member, and a stranger."""
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], FOLDER_SHARING)
    return owner, reader, writer, stranger


def _tag() -> str:
    return uuid.uuid4().hex[:6]


def _folder(owner: Actor, name: str = "", parent_id: str | None = None, **fields) -> str:
    body = {"name": name or f"Project {_tag()}", "parent_id": parent_id, **fields}
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json=body))["id"]


def _share(owner: Actor, folder_id: str, grants: list[dict]) -> None:
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
            )
        )


def _shared_folder(owner: Actor, reader: Actor, writer: Actor) -> str:
    folder_id = _folder(owner)
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
        ],
    )
    return folder_id


def _set_statuses(owner: Actor, folder_id: str, statuses: list[dict]) -> None:
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/update", json={"meta": {"statuses": statuses}}
            )
        )


def _create(actor: Actor, folder_id: str, title: str, **fields) -> httpx.Response:
    with actor.client() as client:
        return client.post(
            f"{TASKS}/create", json={"folder_id": folder_id, "title": title, **fields}
        )


def _task(actor: Actor, folder_id: str, title: str, **fields) -> dict:
    return _ok(_create(actor, folder_id, title, **fields))


def _get(actor: Actor, task_id: str, path: str = "") -> httpx.Response:
    with actor.client() as client:
        return client.get(f"{TASKS}/id/{task_id}{path}")


def _read(actor: Actor, task_id: str) -> dict:
    return _ok(_get(actor, task_id))


def _update(actor: Actor, task_id: str, **changes) -> httpx.Response:
    with actor.client() as client:
        return client.post(f"{TASKS}/id/{task_id}/update", json=changes)


def _delete(actor: Actor, task_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.delete(f"{TASKS}/id/{task_id}/delete")


def _listed(actor: Actor, **params) -> list[dict]:
    with actor.client() as client:
        return _ok(client.get(f"{TASKS}/", params=params))["tasks"]


def _listed_ids(actor: Actor, **params) -> list[str]:
    return [task["id"] for task in _listed(actor, **params)]


def _count(actor: Actor, folder_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(f"{TASKS}/count", params={"folder_id": folder_id})


def _tag_counts(actor: Actor, folder_id: str | None = None) -> dict[str, int]:
    params = {"folder_id": folder_id} if folder_id else {}
    with actor.client() as client:
        counted = _ok(client.get(f"{TASKS}/tags", params=params))
    return {entry["name"]: entry["count"] for entry in counted}


def _tag_names(actor: Actor, task_id: str) -> list[str]:
    return sorted(tag["name"] for tag in _ok(_get(actor, task_id, "/tags")))


def _history(actor: Actor, task_id: str) -> list[dict]:
    return _ok(_get(actor, task_id, "/history"))


def _assignee_entries(actor: Actor, folder_id: str, query: str | None = None) -> list[dict]:
    params = {"folder_id": folder_id, **({"query": query} if query else {})}
    with actor.client() as client:
        return _ok(client.get(f"{TASKS}/assignees", params=params))


def _assignee_ids(actor: Actor, folder_id: str) -> list[str]:
    return [person["id"] for person in _assignee_entries(actor, folder_id)]


def _active_assignee_ids(actor: Actor, folder_id: str) -> list[str]:
    """The people the picker offers: the entries not marked archived."""
    return [
        person["id"]
        for person in _assignee_entries(actor, folder_id)
        if not person.get("archived_at")
    ]


def _chat(actor: Actor, folder_id: str, task_id: str | None, title: str) -> httpx.Response:
    body = {"chat": {"title": title, "messages": [], "history": {}}, "folder_id": folder_id}
    if task_id:
        body["task_id"] = task_id
    with actor.client() as client:
        return client.post("/api/v1/chats/new", json=body)


def test_switching_tasks_off_refuses_every_route_and_on_brings_them_back(
    admin, make_user, preserve
):
    preserve("admin_config")
    _set_config(admin, ENABLE_TASKS=True, ENABLE_FOLDERS=True)
    owner = make_user()
    folder_id = _folder(owner)
    task = _task(owner, folder_id, f"Survives the switch {_tag()}")
    with owner.client() as client:
        assert _ok(client.get("/api/config"))["features"]["enable_tasks"] is True

    _set_config(admin, ENABLE_TASKS=False)
    routes = [
        ("GET", f"{TASKS}/", None),
        ("GET", f"{TASKS}/assignees?folder_id={folder_id}", None),
        ("GET", f"{TASKS}/tags", None),
        ("GET", f"{TASKS}/count?folder_id={folder_id}", None),
        ("POST", f"{TASKS}/create", {"folder_id": folder_id, "title": "while off"}),
        ("GET", f"{TASKS}/id/{task['id']}", None),
        ("GET", f"{TASKS}/id/{task['id']}/tags", None),
        ("POST", f"{TASKS}/id/{task['id']}/tags", {"name": "off"}),
        ("POST", f"{TASKS}/id/{task['id']}/update", {"title": "renamed while off"}),
        ("GET", f"{TASKS}/id/{task['id']}/history", None),
        ("GET", f"{TASKS}/id/{task['id']}/chats", None),
        ("DELETE", f"{TASKS}/id/{task['id']}/delete", None),
    ]
    for actor in (owner, admin):
        with actor.client() as client:
            assert _ok(client.get("/api/config"))["features"]["enable_tasks"] is False, (
                "the app still offers Tasks after the admin switched them off"
            )
            answered = {
                f"{method} {path}": client.request(method, path, json=body).status_code
                for method, path, body in routes
            }
        open_routes = {route: code for route, code in answered.items() if code != 403}
        assert not open_routes, (
            f"with Tasks off these routes still answer {actor.role}: {open_routes}"
        )

    _set_config(admin, ENABLE_TASKS=True)
    kept = _read(owner, task["id"])
    assert (kept["title"], kept["number"]) == (task["title"], task["number"]), (
        f"the task changed while Tasks were off: {kept}"
    )
    assert _ok(_create(owner, folder_id, "after the switch"))["number"] == 2


def test_tasks_are_refused_without_folders(admin, make_user, preserve, tasks_on):
    owner = make_user()
    folder_id = _folder(owner)
    _task(owner, folder_id, f"Before {_tag()}")

    preserve("permissions")
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        permissions["features"] = {**permissions["features"], "folders": False}
        _ok(client.post(PERMISSIONS, json=permissions))
    with owner.client() as client:
        listed = client.get(f"{TASKS}/")
    assert listed.status_code == 403, (
        f"tasks are listed without the Folders permission: {listed.text}"
    )
    refused = _create(owner, folder_id, "no folders")
    assert refused.status_code == 403, f"a task was created without Folders: {refused.text}"

    with admin.client() as client:
        permissions["features"]["folders"] = True
        _ok(client.post(PERMISSIONS, json=permissions))
    _set_config(admin, ENABLE_FOLDERS=False)
    with owner.client() as client:
        listed = client.get(f"{TASKS}/")
    assert listed.status_code == 403, f"tasks are listed with Folders switched off: {listed.text}"


def test_a_new_task_is_numbered_per_folder_and_starts_in_to_do(make_user, tasks_on):
    owner = make_user()
    first_folder, second_folder = _folder(owner, "Garden"), _folder(owner, "Kitchen")
    tag = _tag()

    first = _task(owner, first_folder, f"  Water the roses {tag}  ")
    second = _task(
        owner,
        first_folder,
        f"Prune the hedge {tag}",
        description="the tall one",
        priority="high",
        due_date="2031-04-05",
        assignee_id=owner.id,
    )
    other = _task(owner, second_folder, f"Fix the tap {tag}")

    assert [first["number"], second["number"], other["number"]] == [1, 2, 1], (
        "tasks are not numbered one after another within each folder"
    )
    assert first["title"] == f"Water the roses {tag}", "the title keeps its surrounding spaces"
    assert first["status"] == "todo", f"a new task starts in {first['status']!r}, not To do"
    assert (first["priority"], first["assignee"], first["due_date"]) == (None, None, None)
    assert first["folder"]["name"] == "Garden"
    assert (first["user"]["id"], first["user"]["name"]) == (owner.id, owner.name)
    assert first["write_access"] is True and first["chat_count"] == 0 and first["tags"] == []

    stored = _read(owner, second["id"])
    assert stored["description"] == "the tall one"
    assert (stored["priority"], stored["due_date"]) == ("high", "2031-04-05")
    assert (stored["assignee"]["id"], stored["assignee"]["name"]) == (owner.id, owner.name)
    assert stored["number"] == 2 and stored["folder_id"] == first_folder

    for fields, why in (
        ({"title": "   "}, "a blank title"),
        ({"title": "x", "status": "someday"}, "an unknown status"),
        ({"title": "x", "priority": "whenever"}, "an unknown priority"),
        ({"title": "x", "due_date": "next week"}, "a due date that is no date"),
    ):
        refused = _create(owner, first_folder, **{"title": "", **fields})
        assert refused.status_code in (400, 422), f"a task with {why} was created: {refused.text}"
    assert _ok(_count(owner, first_folder))["count"] == 2, "a refused task was stored anyway"


def test_editing_a_task_changes_what_members_read_and_sets_its_times(crew):
    owner, reader, writer, _ = crew
    folder_id = _shared_folder(owner, reader, writer)
    tag = _tag()
    task = _task(owner, folder_id, f"Draft the plan {tag}")
    assert (task["started_at"], task["completed_at"]) == (None, None)

    _ok(
        _update(
            owner,
            task["id"],
            title=f"Write the plan {tag}",
            description="two pages",
            priority="urgent",
            due_date="2031-01-31",
            status="in_progress",
        )
    )
    seen = _read(reader, task["id"])
    assert seen["title"] == f"Write the plan {tag}" and seen["description"] == "two pages"
    assert (seen["priority"], seen["due_date"], seen["status"]) == (
        "urgent",
        "2031-01-31",
        "in_progress",
    )
    assert seen["started_at"], "a task moved to In progress has no start time"
    assert seen["write_access"] is False, "a reading member is offered to edit the task"

    done = _ok(_update(owner, task["id"], status="done"))
    assert done["completed_at"], "a task moved to Done has no completion time"
    reopened = _ok(_update(owner, task["id"], status="todo"))
    assert (reopened["started_at"], reopened["completed_at"]) == (None, None), (
        f"a task moved back to To do keeps its start or completion time: {reopened}"
    )

    cleared = _ok(_update(owner, task["id"], priority=None, due_date=None, description=None))
    assert (cleared["priority"], cleared["due_date"], cleared["description"]) == (None, None, None)
    assert cleared["title"] == f"Write the plan {tag}", "clearing other fields changed the title"

    for change, why in (
        ({"title": None}, "no title"),
        ({"title": "  "}, "a blank title"),
        ({"status": None}, "no status"),
        ({"status": "someday"}, "an unknown status"),
    ):
        refused = _update(owner, task["id"], **change)
        assert refused.status_code in (400, 422), f"a task was saved with {why}: {refused.text}"
    final = _read(owner, task["id"])
    assert (final["title"], final["status"]) == (f"Write the plan {tag}", "todo")


def test_another_persons_edits_show_in_the_history_with_the_names_of_the_time(crew):
    owner, reader, writer, _ = crew
    folder_id = _shared_folder(owner, reader, writer)
    task = _task(owner, folder_id, f"Order paint {_tag()}")

    _ok(_update(writer, task["id"], status="in_progress"))
    _ok(_update(writer, task["id"], priority="high", assignee_id=writer.id))
    _ok(_update(writer, task["id"], title="Order blue paint", due_date="2031-06-01"))
    _ok(_update(writer, task["id"], description="only changes the text"))

    history = _history(reader, task["id"])
    by_field = {entry["field"]: entry for entry in history}
    assert set(by_field) == {"status", "priority", "assignee_id", "title", "due_date"}, (
        f"the history does not list each changed field once: {[e['field'] for e in history]}"
    )
    assert all((entry["user"] or {}).get("id") == writer.id for entry in history), (
        f"the history does not name the member who made the edits: {history}"
    )
    status = by_field["status"]
    assert (status["old_name"], status["new_name"]) == ("To do", "In progress")
    assert (by_field["priority"]["old_value"], by_field["priority"]["new_value"]) == (None, "high")
    assert by_field["assignee_id"]["new_name"] == writer.name
    assert by_field["title"]["new_value"] == "Order blue paint"
    assert by_field["due_date"]["new_value"] == "2031-06-01"


def test_the_task_list_filters_searches_and_sorts(make_user, tasks_on):
    owner, colleague = make_user(), make_user()
    folder_id, other_folder = _folder(owner), _folder(owner)
    tag = _tag()
    low = _task(owner, folder_id, f"Alpha low {tag}", priority="low")
    urgent = _task(owner, folder_id, f"Beta urgent {tag}", priority="urgent", status="in_progress")
    unset = _task(owner, folder_id, f"Gamma unset {tag}", assignee_id=owner.id)
    elsewhere = _task(owner, other_folder, f"Delta elsewhere {tag}", priority="medium")

    in_folder = _listed_ids(owner, folder_id=folder_id)
    assert sorted(in_folder) == sorted([low["id"], urgent["id"], unset["id"]])
    assert _listed_ids(owner, search=f"Alpha low {tag}") == [low["id"]]
    assert _listed_ids(owner, folder_id=folder_id, search=f"#{urgent['number']}") == [
        urgent["id"]
    ], "searching for a task's number does not find it"
    assert _listed_ids(owner, folder_id=folder_id, status="in_progress") == [urgent["id"]]
    assert sorted(_listed_ids(owner, folder_id=folder_id, priority=["low", "none"])) == sorted(
        [low["id"], unset["id"]]
    ), "the priority filter does not keep the picked priority and tasks without one"
    assert _listed_ids(owner, assigned_to_me=True, search=tag) == [unset["id"]]
    assert _listed_ids(colleague, created_by_me=True) == []
    assert sorted(_listed_ids(owner, created_by_me=True, search=tag)) == sorted(
        [low["id"], urgent["id"], unset["id"], elsewhere["id"]]
    )
    assert _listed_ids(owner, folder=[other_folder]) == [elsewhere["id"]]

    by_priority = _listed_ids(owner, search=tag, sort_by="priority", sort_dir="desc")
    assert by_priority == [urgent["id"], elsewhere["id"], low["id"], unset["id"]], (
        "sorting by priority does not put the most urgent first and tasks without one last"
    )
    by_title = _listed_ids(owner, search=tag, sort_by="title", sort_dir="asc")
    assert by_title == [low["id"], urgent["id"], elsewhere["id"], unset["id"]]
    with owner.client() as client:
        page = _ok(client.get(f"{TASKS}/", params={"search": tag}))
        unknown_sort = client.get(f"{TASKS}/", params={"sort_by": "mood"})
    assert (page["total"], page["has_more"]) == (4, False)
    assert unknown_sort.status_code in (400, 422), (
        f"an unknown sort was accepted: {unknown_sort.text}"
    )


def test_who_reads_and_edits_a_task_follows_its_folder(crew, admin):
    owner, reader, writer, stranger = crew
    tag = _tag()
    folder_id = _shared_folder(owner, reader, writer)
    subfolder_id = _folder(owner, parent_id=folder_id)
    task = _task(owner, folder_id, f"Shared plan {tag}", tags=[f"secret-{tag}"])
    deep = _task(owner, subfolder_id, f"Deep plan {tag}")
    private_folder = _folder(owner)
    private = _task(owner, private_folder, f"Private plan {tag}", tags=[f"hidden-{tag}"])

    listed = {entry["id"]: entry for entry in _listed(reader, search=tag)}
    assert set(listed) == {task["id"], deep["id"]}, (
        "a reading member does not see exactly the shared folder's tasks, its subfolder's included"
    )
    assert not any(entry["write_access"] for entry in listed.values())
    for path in ("", "/history", "/chats", "/tags"):
        assert _get(reader, task["id"], path).status_code == 200, f"the reader cannot open {path}"
    assert _ok(_count(reader, folder_id))["count"] == 2
    for attempt, response in (
        ("rename", _update(reader, task["id"], title="taken over")),
        ("delete", _delete(reader, task["id"])),
        ("create", _create(reader, folder_id, "pushed in")),
        ("tag", _post_tag(reader, task["id"], "graffiti")),
    ):
        assert response.status_code in REFUSED, f"a reading member could {attempt}: {response.text}"
    assert _read(owner, task["id"])["title"] == f"Shared plan {tag}"
    assert _tag_names(owner, task["id"]) == [f"secret-{tag}"]

    made = _task(writer, folder_id, f"Writer's task {tag}")
    assert made["write_access"] is True and made["user"]["id"] == writer.id
    assert _ok(_update(writer, task["id"], priority="low"))["priority"] == "low"
    assert made["id"] in _listed_ids(owner, folder_id=folder_id)

    assert _listed_ids(stranger, search=tag) == [], "a stranger finds someone else's tasks"
    leaked_tags = {name for name in _tag_counts(stranger) if tag in name}
    assert not leaked_tags, f"a stranger's tag counts show another person's tags: {leaked_tags}"
    for task_id in (task["id"], private["id"]):
        for path in ("", "/history", "/chats", "/tags"):
            opened = _get(stranger, task_id, path)
            assert opened.status_code == 404, (
                f"a stranger opens {path or 'the task'}: {opened.text}"
            )
            assert tag not in opened.text
        for attempt, response in (
            ("rename", _update(stranger, task_id, title="taken over")),
            ("delete", _delete(stranger, task_id)),
            ("tag", _post_tag(stranger, task_id, "graffiti")),
        ):
            assert response.status_code == 404, f"a stranger could {attempt}: {response.text}"
    for folder in (folder_id, private_folder):
        assert _count(stranger, folder).status_code == 404, "a stranger counts a folder's tasks"
        with stranger.client() as client:
            people = client.get(f"{TASKS}/assignees", params={"folder_id": folder})
            tags = client.get(f"{TASKS}/tags", params={"folder_id": folder})
        assert people.status_code == 404, f"a stranger lists who works on a folder: {people.text}"
        assert tag not in tags.text, f"a stranger reads a folder's task tags: {tags.text}"
        assert _create(stranger, folder, "pushed in").status_code == 404

    assert _listed_ids(admin, search=f"Private plan {tag}") == [], (
        "an admin lists a task in a folder nobody shared with them"
    )
    assert _read(owner, private["id"])["title"] == f"Private plan {tag}"

    _share(owner, folder_id, [])
    assert _listed_ids(reader, search=tag) == [], "a former member still lists the folder's tasks"
    assert _get(reader, task["id"]).status_code == 404, "a former member still opens the task"


def _post_tag(actor: Actor, task_id: str, name: str) -> httpx.Response:
    with actor.client() as client:
        return client.post(f"{TASKS}/id/{task_id}/tags", json={"name": name})


def test_a_task_is_deleted_by_its_creator_the_folder_owner_or_an_admin(crew, admin):
    owner, reader, writer, _ = crew
    folder_id = _folder(owner)
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
            grant("user", admin.id, "read"),
            grant("user", admin.id, "write"),
        ],
    )
    tag = _tag()
    owners = _task(owner, folder_id, f"Owner's {tag}", tags=[f"gone-{tag}"])
    writers = _task(writer, folder_id, f"Writer's {tag}")
    writers_second = _task(writer, folder_id, f"Writer's second {tag}")
    owners_second = _task(owner, folder_id, f"Owner's second {tag}")

    refused = _delete(writer, owners["id"])
    assert refused.status_code == 403, f"a member deleted the owner's task: {refused.text}"
    assert _ok(_delete(writer, writers["id"])) is True
    assert _ok(_delete(owner, writers_second["id"])) is True, (
        "the folder owner cannot delete a task a member created in their folder"
    )
    assert _ok(_delete(admin, owners_second["id"])) is True

    assert _ok(_delete(owner, owners["id"])) is True
    for task in (owners, writers, writers_second, owners_second):
        assert _get(owner, task["id"]).status_code == 404, f"{task['title']} is still readable"
        assert _get(owner, task["id"], "/history").status_code == 404
    assert _listed_ids(owner, folder_id=folder_id) == []
    assert _ok(_count(owner, folder_id))["count"] == 0
    assert f"gone-{tag}" not in _tag_counts(owner, folder_id), (
        "a deleted task's tag is still counted in the folder"
    )


def test_tasks_are_assigned_to_people_who_can_edit_the_folder(crew):
    owner, reader, writer, stranger = crew
    folder_id = _shared_folder(owner, reader, writer)
    tag = _tag()

    with owner.client() as client:
        offered = _ok(client.get(f"{TASKS}/assignees", params={"folder_id": folder_id}))
    assert [person["id"] for person in offered] == [owner.id, writer.id], (
        f"the assignee picker does not offer the owner first and then the writing member: {offered}"
    )
    assert reader.id not in _assignee_ids(reader, folder_id)

    task = _task(owner, folder_id, f"Paint the fence {tag}")
    for person in (reader, stranger):
        refused = _update(owner, task["id"], assignee_id=person.id)
        assert refused.status_code == 400, f"a task was assigned to {person.name}: {refused.text}"
        refused = _create(owner, folder_id, f"Assigned elsewhere {tag}", assignee_id=person.id)
        assert refused.status_code == 400, f"a task was created for {person.name}: {refused.text}"
    assert _read(owner, task["id"])["assignee"] is None

    assigned = _ok(_update(owner, task["id"], assignee_id=writer.id))
    assert (assigned["assignee"]["id"], assigned["assignee"]["name"]) == (writer.id, writer.name)
    assert _listed_ids(writer, assigned_to_me=True) == [task["id"]]
    assert _listed_ids(owner, assigned_to_me=True, search=tag) == []
    assert _listed_ids(owner, folder_id=folder_id, assignee_id=writer.id) == [task["id"]]

    with writer.client() as client:
        entries = _ok(client.get(INBOX, params={"limit": 50}))["items"]
    about = [entry for entry in entries if entry["object_id"] == task["id"]]
    assert about, "the new assignee is not told about the task in their inbox"
    assert (about[0]["actor"] or {}).get("id") == owner.id

    _ok(_update(owner, task["id"], assignee_id=None))
    assert _listed_ids(writer, assigned_to_me=True) == []


@pytest.mark.parametrize(
    "lost_by",
    [
        "the share taken back",
        "removal from the group",
        "the group deleted",
        "the group moved under another parent",
        "deleting the account",
        "moving the folder out of the shared one",
    ],
)
def test_an_assignee_who_loses_access_is_no_longer_assigned(admin, crew, make_user, lost_by):
    """Known bug, see issue #35707: losing write access through a group (removed from it, the
    group deleted or moved under another parent) leaves the person assigned (dev 7de92922f clears
    assignees only on share and folder moves)."""
    owner, reader, _, _ = crew
    assignee = make_user()
    shared_folder = _folder(owner)
    folder_id = _folder(owner, parent_id=shared_folder)
    # For the move, the folder is shared with a parent group the assignee's group inherits from.
    parent_id = make_group(admin, []) if lost_by == "the group moved under another parent" else None
    group_id = make_group(admin, [assignee], parent_id=parent_id)
    shared_group_id = parent_id or group_id
    _share(
        owner,
        shared_folder,
        [
            grant("user", reader.id, "read"),
            grant("group", shared_group_id, "read"),
            grant("group", shared_group_id, "write"),
        ],
    )
    task = _task(owner, folder_id, f"Handed over {_tag()}", assignee_id=assignee.id)
    assert _read(owner, task["id"])["assignee"]["id"] == assignee.id
    assert _get(assignee, task["id"]).status_code == 200, "the group member cannot open the task"

    with admin.client() as client:
        if lost_by == "the share taken back":
            _share(owner, shared_folder, [grant("user", reader.id, "read")])
        elif lost_by == "removal from the group":
            _ok(
                client.post(
                    f"/api/v1/groups/id/{group_id}/users/remove",
                    json={"user_ids": [assignee.id]},
                )
            )
        elif lost_by == "the group deleted":
            _ok(client.delete(f"/api/v1/groups/id/{group_id}/delete"))
        elif lost_by == "the group moved under another parent":
            group = _ok(client.get(f"/api/v1/groups/id/{group_id}"))
            _ok(
                client.post(
                    f"/api/v1/groups/id/{group_id}/update",
                    json={
                        "name": group["name"],
                        "description": group["description"],
                        "parent_group_id": make_group(admin, []),
                    },
                )
            )
        elif lost_by == "deleting the account":
            _ok(client.delete(f"/api/v1/users/{assignee.id}"))
        else:
            with owner.client() as owner_client:
                _ok(
                    owner_client.post(
                        f"/api/v1/folders/{folder_id}/update/parent", json={"parent_id": None}
                    )
                )
    if lost_by != "deleting the account":
        assert _get(assignee, task["id"]).status_code == 404, (
            f"after {lost_by} the task still opens"
        )

    stored = _read(owner, task["id"])
    assert stored["assignee_id"] is None and stored["assignee"] is None, (
        f"after {lost_by} the task is still assigned to someone who cannot edit it: "
        f"{stored['assignee_id']}"
    )
    assert task["id"] in _listed_ids(owner, folder_id=folder_id, assignee_id="none"), (
        f"after {lost_by} the task is not among the unassigned ones"
    )


@pytest.mark.parametrize("lost_by", ["removal from the group", "the group deleted"])
def test_an_assignee_who_still_edits_through_another_group_stays_assigned(
    admin, crew, make_user, lost_by
):
    owner, _, _, _ = crew
    assignee = make_user()
    folder_id = _folder(owner)
    group_id = make_group(admin, [assignee])
    other_group_id = make_group(admin, [assignee])
    _share(
        owner,
        folder_id,
        [
            grant("group", group_id, "read"),
            grant("group", group_id, "write"),
            grant("group", other_group_id, "read"),
            grant("group", other_group_id, "write"),
        ],
    )
    task = _task(owner, folder_id, f"Handed over {_tag()}", assignee_id=assignee.id)

    with admin.client() as client:
        if lost_by == "removal from the group":
            _ok(
                client.post(
                    f"/api/v1/groups/id/{group_id}/users/remove",
                    json={"user_ids": [assignee.id]},
                )
            )
        else:
            _ok(client.delete(f"/api/v1/groups/id/{group_id}/delete"))

    assert _get(assignee, task["id"]).status_code == 200, (
        f"after {lost_by} the assignee lost a task they still edit through another group"
    )
    assert _read(owner, task["id"])["assignee_id"] == assignee.id, (
        f"after {lost_by} the task was unassigned from someone who still edits it"
    )


@pytest.fixture
def idp():
    return shared_provider()


@pytest.fixture
def directory(instance_with, idp, preserve):
    """An instance whose groups a directory manages, through SCIM and the SSO groups claim."""
    managed = instance_with({**SCIM_ENV, **sso_env(idp)})
    preserve("admin_config", on=managed)
    # SSO accounts start as users, so they can use what their groups give them.
    _set_config(admin_of(managed), ENABLE_TASKS=True, ENABLE_FOLDERS=True, DEFAULT_USER_ROLE="user")
    return managed


@pytest.mark.slow
@pytest.mark.parametrize("dropped_by", ["a SCIM removal", "an SSO sign-in without the group"])
def test_an_assignee_the_directory_drops_from_the_group_is_no_longer_assigned(
    directory, idp, dropped_by
):
    """Known bug, see issue #35707: the person stays assigned after the directory drops them."""
    owner = create_user(directory)
    make_group(admin_of(directory), [owner], FOLDER_SHARING)
    with (
        group_named(directory, f"editors-{_tag()}") as editors,
        group_named(directory, f"elsewhere-{_tag()}") as elsewhere,
        oauth_settings(directory, ENABLE_OAUTH_GROUP_MANAGEMENT=True),
    ):
        person = idp.sign_in_as(groups=[editors["name"]])
        signed_in = sign_in(directory)
        assert signed_in.token, f"the SSO sign-in failed: {signed_in.error}"
        account = session_user(directory, signed_in.token)
        assignee = Actor(
            id=account["id"],
            name=account["name"],
            email=account["email"],
            password="",
            role=account["role"],
            token=signed_in.token,
            base_url=directory.base_url,
        )
        folder_id = _folder(owner)
        _share(
            owner,
            folder_id,
            [grant("group", editors["id"], "read"), grant("group", editors["id"], "write")],
        )
        task = _task(owner, folder_id, f"Handed over {_tag()}", assignee_id=assignee.id)
        assert _get(assignee, task["id"]).status_code == 200, (
            "the group member cannot open the task"
        )

        if dropped_by == "a SCIM removal":
            with scim_client(directory) as scim:
                removed = scim.patch(
                    f"/Groups/{editors['id']}",
                    json={
                        "schemas": [PATCH_SCHEMA],
                        "Operations": [
                            {"op": "remove", "path": f'members[value eq "{assignee.id}"]'}
                        ],
                    },
                )
            assert removed.status_code == 200, f"the SCIM removal failed: {removed.text}"
        else:
            idp.sign_in_as(**{**person, "groups": [elsewhere["name"]]})
            again = sign_in(directory)
            assert again.token, f"the second SSO sign-in failed: {again.error}"

        assert _get(assignee, task["id"]).status_code == 404, (
            f"after {dropped_by} the task still opens"
        )
        stored = _read(owner, task["id"])
        assert stored["assignee_id"] is None, (
            f"after {dropped_by} the task is still assigned to someone who cannot edit it: "
            f"{stored['assignee_id']}"
        )


def test_moving_a_task_to_another_folder_renumbers_it_and_keeps_only_a_valid_assignee(crew):
    owner, reader, writer, _ = crew
    shared_folder = _shared_folder(owner, reader, writer)
    target = _folder(owner, "Archive shelf")
    _set_statuses(
        owner,
        target,
        [
            {"id": "queued", "name": "Queued", "glyph": "todo"},
            {"id": "working", "name": "Working", "glyph": "in_progress"},
        ],
    )
    _task(owner, target, "Already here")
    task = _task(
        owner, shared_folder, f"Travelling {_tag()}", status="in_progress", assignee_id=writer.id
    )
    locked_folder = _folder(writer)

    refused = _update(writer, task["id"], folder_id=target)
    assert refused.status_code in REFUSED, (
        f"a member moved a task into a private folder: {refused.text}"
    )
    refused = _update(owner, task["id"], folder_id=locked_folder)
    assert refused.status_code in REFUSED, (
        f"a task was moved into someone else's folder: {refused.text}"
    )
    assert _read(owner, task["id"])["folder_id"] == shared_folder

    moved = _ok(_update(owner, task["id"], folder_id=target))
    assert (moved["folder_id"], moved["number"]) == (target, 2), (
        f"a moved task does not take the new folder's next number: #{moved['number']}"
    )
    assert moved["status"] == "working", (
        f"a task in progress lands in {moved['status']!r}, not the new folder's in-progress status"
    )
    assert moved["assignee"] is None, "the task kept an assignee who cannot edit its new folder"
    assert _get(reader, task["id"]).status_code == 404, "the old folder's member still opens it"
    assert task["id"] not in _listed_ids(owner, folder_id=shared_folder)

    by_field = {entry["field"]: entry for entry in _history(owner, task["id"])}
    assert (by_field["folder_id"]["new_value"], by_field["folder_id"]["new_name"]) == (
        target,
        "Archive shelf",
    ), f"the history does not record the move: {by_field}"


def test_a_folders_own_statuses_and_removing_one(make_user, tasks_on):
    owner = make_user()
    folder_id = _folder(owner)
    plain_folder = _folder(owner)
    statuses = [
        {"id": "triage", "name": "Triage", "glyph": "backlog"},
        {"id": "ready", "name": "Ready", "glyph": "todo"},
        {"id": "doing", "name": "Doing", "glyph": "in_progress"},
        {"id": "review", "name": "Review", "glyph": "in_progress"},
        {"id": "shipped", "name": "Shipped", "glyph": "done"},
    ]
    _set_statuses(owner, folder_id, statuses)
    tag = _tag()

    new = _task(owner, folder_id, f"Fresh {tag}")
    assert new["status"] == "ready", f"a new task starts in {new['status']!r}, not the first to-do"
    assert [item["id"] for item in new["folder"]["statuses"]] == [item["id"] for item in statuses]
    doing = _task(owner, folder_id, f"Underway {tag}", status="doing")
    shipped = _task(owner, folder_id, f"Out {tag}", status="shipped")
    plain_done = _task(owner, plain_folder, f"Plain done {tag}", status="done")
    assert _create(owner, folder_id, "default id", status="todo").status_code == 400, (
        "a folder with its own statuses accepts the default workflow's"
    )

    done_anywhere = _listed_ids(owner, search=tag, category="done")
    assert sorted(done_anywhere) == sorted([shipped["id"], plain_done["id"]]), (
        "the Done category across folders does not hold each folder's done status"
    )

    _set_statuses(owner, folder_id, [item for item in statuses if item["id"] != "doing"])
    remapped = _read(owner, doing["id"])
    assert remapped["status"] == "review", (
        f"a task on a removed in-progress status moved to {remapped['status']!r}, "
        "not the in-progress status that is left"
    )
    assert _read(owner, new["id"])["status"] == "ready"


def test_task_tags_are_shared_in_the_folder_and_filter_the_list(crew):
    owner, reader, writer, _ = crew
    folder_id = _shared_folder(owner, reader, writer)
    tag = _tag()
    bug, ui = f"Bug {tag}", f"UI {tag}"
    first = _task(owner, folder_id, f"Crash {tag}", tags=[bug, ui, bug])
    second = _task(writer, folder_id, f"Flicker {tag}", tags=[ui])
    plain = _task(owner, folder_id, f"Untagged {tag}")

    assert _tag_names(reader, first["id"]) == sorted([bug, ui]), "a repeated tag was stored twice"
    counts = _tag_counts(reader, folder_id)
    assert (counts.get(bug), counts.get(ui)) == (1, 2), f"the folder's tag counts read {counts}"

    with writer.client() as client:
        added = _ok(client.post(f"{TASKS}/id/{plain['id']}/tags", json={"name": bug}))
        removed = _ok(client.request("DELETE", f"{TASKS}/id/{first['id']}/tags", json={"name": ui}))
        refused = client.post(f"{TASKS}/id/{plain['id']}/tags", json={"name": "None"})
    assert [entry["name"] for entry in added] == [bug]
    assert [entry["name"] for entry in removed] == [bug]
    assert refused.status_code == 400, f"a tag named None was added: {refused.text}"
    assert _create(owner, folder_id, "x", tags=["none"]).status_code in (400, 422)

    bug_id = next(entry["id"] for entry in _ok(_get(owner, plain["id"], "/tags")))
    assert sorted(_listed_ids(owner, folder_id=folder_id, tag=bug_id)) == sorted(
        [first["id"], plain["id"]]
    )
    assert _listed_ids(owner, folder_id=folder_id, tag="none") == [], (
        "every task carries a tag, yet some are listed as untagged"
    )
    assert second["id"] not in _listed_ids(owner, folder_id=folder_id, tag=bug_id)

    with owner.client() as client:
        colored = client.patch(
            f"{TASKS}/id/{first['id']}/tags", json={"name": bug, "color": "blue"}
        )
    assert colored.status_code == 200, colored.text
    assert {entry["name"]: entry["color"] for entry in _read(reader, plain["id"])["tags"]} == {
        bug: "blue"
    }, "a tag's color is not the same on every task of the folder"


def test_chats_started_from_a_task_are_listed_on_it_and_outlive_it(crew):
    owner, reader, writer, stranger = crew
    folder_id = _shared_folder(owner, reader, writer)
    other_folder = _folder(owner)
    tag = _tag()
    task = _task(owner, folder_id, f"Research {tag}")

    chat = _ok(_chat(owner, folder_id, task["id"], f"Looking into it {tag}"))
    assert chat["task_id"] == task["id"] and chat["folder_id"] == folder_id
    listed = _ok(_get(owner, task["id"], "/chats"))
    assert [(entry["id"], entry["owner_name"]) for entry in listed] == [(chat["id"], owner.name)]
    assert _read(owner, task["id"])["chat_count"] == 1

    for actor, target, why in (
        (owner, other_folder, "in another folder than the task's"),
        (stranger, None, "by someone who cannot read the task"),
        (reader, folder_id, "by a member who may only read the folder"),
    ):
        refused = _chat(actor, target, task["id"], f"Hijack {tag}")
        assert refused.status_code in REFUSED, (
            f"a chat was linked to the task {why}: {refused.text}"
        )
    assert [entry["id"] for entry in _ok(_get(owner, task["id"], "/chats"))] == [chat["id"]]

    with owner.client() as client:
        _ok(client.post(f"/api/v1/chats/{chat['id']}/archive"))
    assert _ok(_get(owner, task["id"], "/chats")) == [], (
        "an archived chat is still listed on its task"
    )
    with owner.client() as client:
        _ok(client.post(f"/api/v1/chats/{chat['id']}/archive"))

    assert _ok(_delete(owner, task["id"])) is True
    with owner.client() as client:
        kept = client.get(f"/api/v1/chats/{chat['id']}")
    assert kept.status_code == 200, f"deleting the task deleted its chat: {kept.text}"
    assert kept.json()["task_id"] is None, "the kept chat still points at the deleted task"


def test_task_comments_follow_the_folder(admin, crew, preserve):
    owner, reader, writer, stranger = crew
    preserve("admin_config")
    switch_comments(admin, True)
    folder_id = _shared_folder(owner, reader, writer)
    task = _task(owner, folder_id, f"Discuss {_tag()}")

    posted = comment(owner, "task", task["id"], "first thoughts")
    assert posted.status_code == 200, posted.text
    seen = thread(reader, "task", task["id"])
    assert seen.status_code == 200, seen.text
    assert "first thoughts" in seen.text, "a member of the folder does not see the task's comments"
    assert comment(reader, "task", task["id"], "a reader's reply").status_code == 200

    hidden = thread(stranger, "task", task["id"])
    assert hidden.status_code in REFUSED and "first thoughts" not in hidden.text
    assert comment(stranger, "task", task["id"], "drive-by").status_code in REFUSED


@pytest.mark.parametrize("delete_contents", [False, True], ids=["keep contents", "delete contents"])
def test_deleting_a_folder_deletes_its_tasks(make_user, tasks_on, delete_contents):
    owner = make_user()
    tag = _tag()
    folder_id = _folder(owner)
    subfolder_id = _folder(owner, parent_id=folder_id)
    neighbour = _folder(owner)
    top = _task(owner, folder_id, f"Top {tag}")
    second = _task(owner, folder_id, f"Second {tag}")
    deep = _task(owner, subfolder_id, f"Deep {tag}")
    kept = _task(owner, neighbour, f"Neighbour {tag}")
    chat = _ok(_chat(owner, folder_id, top["id"], f"About the top {tag}"))

    assert _ok(_count(owner, folder_id))["count"] == 3, (
        "the count a folder delete warns with leaves out its subfolder's tasks"
    )
    with owner.client() as client:
        _ok(
            client.delete(
                f"/api/v1/folders/{folder_id}", params={"delete_contents": delete_contents}
            )
        )
        stored_chat = client.get(f"/api/v1/chats/{chat['id']}")

    for task in (top, second, deep):
        assert _get(owner, task["id"]).status_code == 404, f"{task['title']} outlived its folder"
    assert _listed_ids(owner, search=tag) == [kept["id"]]
    if delete_contents:
        assert stored_chat.status_code in (401, 404), "the folder's chat survived its delete"
    else:
        assert stored_chat.status_code == 200, f"the kept chat is gone: {stored_chat.text}"
        assert stored_chat.json()["task_id"] is None, "the kept chat still points at a deleted task"


TASK_TOOLS = {"search_tasks", "manage_task"}


def _tool(actor: Actor, upstream, name: str, **arguments) -> dict | list:
    """What a builtin task tool returned when the scripted model called it for `actor`."""
    options = arguments.pop("options", {})
    with actor.client() as client:
        return json.loads(run_tool(client, upstream, name, arguments, **options))


def test_the_model_finds_creates_and_changes_tasks_as_the_user_may(crew, upstream):
    owner, reader, writer, stranger = crew
    tag = _tag()
    folder_name = f"Roadmap {tag}"
    folder_id = _folder(owner, folder_name)
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
        ],
    )
    title = f"Ship the release {tag}"

    created = _tool(
        writer,
        upstream,
        "manage_task",
        method="create",
        folder=folder_name,
        task={
            "title": title,
            "priority": "high",
            "assignee": "me",
            "tags": "bug, ui",
        },
    )
    assert (created["number"], created["folder"], created["status"]) == (1, folder_name, "To do")
    assert (created["assignee"], sorted(created["tags"])) == (writer.name, ["bug", "ui"])
    [stored] = _listed(owner, folder_id=folder_id)
    assert (stored["title"], stored["user"]["id"], stored["priority"]) == (title, writer.id, "high")
    assert stored["assignee"]["id"] == writer.id

    refused = _tool(
        reader,
        upstream,
        "manage_task",
        method="create",
        folder=folder_name,
        task={"title": f"Not mine {tag}"},
    )
    assert "error" in refused, f"the model created a task for a reading member: {refused}"
    assert _ok(_count(owner, folder_id))["count"] == 1

    found = _tool(reader, upstream, "search_tasks", folder=folder_name)
    assert [entry["title"] for entry in found] == [title]
    assert _tool(stranger, upstream, "search_tasks", query=tag) == [], (
        "the model finds another person's tasks for a stranger"
    )
    hidden = _tool(stranger, upstream, "manage_task", method="view", number="1", folder=folder_name)
    assert "error" in hidden and tag not in json.dumps(hidden.get("title", ""))

    updated = _tool(
        writer,
        upstream,
        "manage_task",
        method="update",
        number="#1",
        folder=folder_name,
        task={"status": "In progress", "tags": "bug"},
    )
    assert updated["status"] == "In progress", f"the model's status change came back as {updated}"
    stored = _read(owner, stored["id"])
    assert stored["status"] == "in_progress" and [entry["name"] for entry in stored["tags"]] == [
        "bug"
    ]
    denied = _tool(
        reader,
        upstream,
        "manage_task",
        method="update",
        number="1",
        folder=folder_name,
        task={"title": "taken over"},
    )
    assert "error" in denied and _read(owner, stored["id"])["title"] == title

    chat = _ok(_chat(owner, folder_id, stored["id"], f"Working on it {tag}"))
    this_task = _tool(
        owner, upstream, "manage_task", method="view", options={"chat_id": chat["id"]}
    )
    assert this_task.get("title") == title, (
        f"in a chat started from a task the model does not get that task: {this_task}"
    )


STATUS_CATEGORIES = ("backlog", "todo", "in_progress", "waiting", "done", "canceled")


def _search(actor: Actor, upstream, **arguments) -> dict | list:
    return _tool(actor, upstream, "search_tasks", **arguments)


def _found_titles(found: dict | list) -> list[str]:
    assert isinstance(found, list), f"the model's task search answered with no tasks: {found}"
    return sorted(entry["title"] for entry in found)


def _refused_with_nothing_listed(found: dict | list, tasks: list[dict], why: str) -> str:
    error = found.get("error") if isinstance(found, dict) else None
    assert error, f"the model's task search for {why} gave no error: {found}"
    shown = [task["title"] for task in tasks if task["title"] in json.dumps(found)]
    assert not shown, f"the model's task search for {why} still shows {shown}: {found}"
    return error


def test_the_model_finds_tasks_by_the_person_they_are_assigned_to(admin, crew, make_user, upstream):
    owner, reader, writer, _ = crew
    group_writer = make_user()
    tag = _tag()
    folder_name = f"Launch {tag}"
    folder_id = _folder(owner, folder_name)
    group_id = make_group(admin, [group_writer])
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
            grant("group", group_id, "read"),
            grant("group", group_id, "write"),
        ],
    )
    other_folder = _folder(owner, f"Errands {tag}")
    owners = _task(owner, folder_id, f"Owner's plan {tag}", assignee_id=owner.id)
    writers = _task(owner, folder_id, f"Writer's draft {tag}", assignee_id=writer.id)
    writers_started = _task(
        owner, folder_id, f"Writer's build {tag}", assignee_id=writer.id, status="in_progress"
    )
    groups = _task(owner, folder_id, f"Group's review {tag}", assignee_id=group_writer.id)
    unassigned = _task(owner, folder_id, f"Nobody's yet {tag}")
    owners_errand = _task(owner, other_folder, f"Owner's errand {tag}", assignee_id=owner.id)
    unassigned_errand = _task(owner, other_folder, f"Open errand {tag}")

    writers_titles = sorted([writers["title"], writers_started["title"]])
    for spelling in (writer.name, writer.name.lower(), writer.email, writer.email.upper()):
        found = _search(reader, upstream, folder=folder_name, assignee=spelling)
        assert _found_titles(found) == writers_titles, (
            f"searching the folder for {spelling!r} lists more or less than the writer's: {found}"
        )
        assert {entry["assignee"] for entry in found} == {writer.name}
    by_owner = _search(reader, upstream, folder=folder_name, assignee=owner.email)
    assert _found_titles(by_owner) == [owners["title"]], (
        f"searching a folder by its owner's email lists other tasks or folders: {by_owner}"
    )
    by_group_writer = _search(reader, upstream, folder=folder_name, assignee=group_writer.name)
    assert _found_titles(by_group_writer) == [groups["title"]], (
        f"a person who edits the folder through a group is not found by name: {by_group_writer}"
    )
    started = _search(
        reader, upstream, folder=folder_name, assignee=writer.email, status="in_progress"
    )
    assert _found_titles(started) == [writers_started["title"]], (
        f"the person and status filters do not narrow the search together: {started}"
    )

    nobodys = _search(reader, upstream, folder=folder_name, assignee="none")
    assert _found_titles(nobodys) == [unassigned["title"]], (
        f"searching for unassigned tasks does not list exactly the folder's open one: {nobodys}"
    )
    everywhere = _search(owner, upstream, query=tag, assignee="none")
    assert _found_titles(everywhere) == sorted([unassigned["title"], unassigned_errand["title"]]), (
        f"without a folder the unassigned tasks of every folder are not listed: {everywhere}"
    )
    mine = _search(owner, upstream, query=tag, assignee="me")
    assert _found_titles(mine) == sorted([owners["title"], owners_errand["title"]]), (
        f"'me' does not list exactly the caller's tasks across their folders: {mine}"
    )
    writers_own = _search(writer, upstream, folder=folder_name, assignee="me")
    assert _found_titles(writers_own) == writers_titles, (
        f"'me' does not list exactly the writing member's tasks: {writers_own}"
    )

    chat_id = _ok(_chat(owner, folder_id, None, f"Who does what {tag}"))["id"]
    in_folder_chat = _search(owner, upstream, assignee=writer.name, options={"chat_id": chat_id})
    assert _found_titles(in_folder_chat) == writers_titles, (
        f"in a chat filed in the folder a name does not search that folder: {in_folder_chat}"
    )
    without_folder = _search(reader, upstream, assignee=writer.name)
    error = _refused_with_nothing_listed(without_folder, [writers, writers_started], "no folder")
    assert "folder" in error.lower(), (
        f"a name searched outside any folder does not ask for the folder: {error}"
    )


def test_the_models_search_by_person_refuses_who_it_cannot_tell_and_tells_strangers_nothing(
    crew, make_user, upstream
):
    owner, reader, writer, stranger = crew
    namesake = make_user(name=writer.name)
    tag = _tag()
    folder_name = f"Payroll {tag}"
    folder_id = _folder(owner, folder_name)
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
            grant("user", namesake.id, "read"),
            grant("user", namesake.id, "write"),
        ],
    )
    tasks = [
        _task(owner, folder_id, f"Writer's {tag}", assignee_id=writer.id),
        _task(owner, folder_id, f"Namesake's {tag}", assignee_id=namesake.id),
        _task(owner, folder_id, f"Unclaimed {tag}"),
    ]

    by_email = _search(owner, upstream, folder=folder_name, assignee=writer.email)
    assert _found_titles(by_email) == [tasks[0]["title"]], (
        f"the email of one of two people sharing a name does not tell them apart: {by_email}"
    )
    for person, why in (
        (reader.name, "a member who may only read the folder"),
        (stranger.email, "someone outside the folder"),
        (writer.name, "a name two people in the folder share"),
        (f"Nobody {tag}", "a name nobody has"),
    ):
        found = _search(owner, upstream, folder=folder_name, assignee=person)
        _refused_with_nothing_listed(found, tasks, why)

    unknown_status = _search(owner, upstream, folder=folder_name, status="doing")
    error = _refused_with_nothing_listed(unknown_status, tasks, "the status 'doing'")
    missing = [category for category in STATUS_CATEGORIES if category not in error]
    assert not missing, f"the error for an unknown status does not offer {missing}: {error}"

    made_up_folder, made_up_person = f"Made up {tag}", f"nobody-{tag}@example.com"
    about_member = _search(stranger, upstream, folder=folder_name, assignee=writer.email)
    about_nobody = _search(stranger, upstream, folder=made_up_folder, assignee=made_up_person)
    answered_about_member = (
        json.dumps(about_member).replace(folder_name, "<folder>").replace(writer.email, "<person>")
    )
    answered_about_nobody = (
        json.dumps(about_nobody)
        .replace(made_up_folder, "<folder>")
        .replace(made_up_person, "<person>")
    )
    assert answered_about_member == answered_about_nobody, (
        "a stranger tells a folder's member from a made-up person by how the search answers: "
        f"{about_member} versus {about_nobody}"
    )
    assert writer.name not in answered_about_member and folder_id not in answered_about_member
    assert not any(task["title"] in answered_about_member for task in tasks)


def test_the_model_finds_the_tasks_an_archived_assignee_still_holds(
    admin, crew, make_user, upstream
):
    owner, reader, _, _ = crew
    leaver = make_user()
    tag = _tag()
    folder_name = f"Handover {tag}"
    folder_id = _folder(owner, folder_name)
    _share(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", leaver.id, "read"),
            grant("user", leaver.id, "write"),
        ],
    )
    left_behind = _task(owner, folder_id, f"Left behind {tag}", assignee_id=leaver.id)
    still_owned = _task(owner, folder_id, f"Still owned {tag}", assignee_id=owner.id)
    _archive_user(admin, leaver)
    assert _listed_ids(reader, folder_id=folder_id, assignee_id=leaver.id) == [left_behind["id"]], (
        "the folder's own task list no longer filters to the archived assignee"
    )

    for spelling in (leaver.name, leaver.email):
        found = _search(reader, upstream, folder=folder_name, assignee=spelling)
        assert _found_titles(found) == [left_behind["title"]], (
            f"the model's search for {spelling!r} does not find the task the archived person "
            f"still holds, which the folder's Assignee filter shows: {found}"
        )

    # Finding an archived person must not let the model assign them a task.
    handed_over = _tool(
        owner,
        upstream,
        "manage_task",
        method="create",
        folder=folder_name,
        task={"title": f"Hand over {tag}", "assignee": leaver.name},
    )
    assert "error" in handed_over, f"the model gave the archived person a new task: {handed_over}"
    reassigned = _tool(
        owner,
        upstream,
        "manage_task",
        method="update",
        number=str(still_owned["number"]),
        folder=folder_name,
        task={"assignee": leaver.email},
    )
    assert "error" in reassigned, f"the model moved a task onto the archived person: {reassigned}"
    assert _listed_ids(owner, folder_id=folder_id, assignee_id=leaver.id) == [left_behind["id"]], (
        "the archived person holds a task the model was refused"
    )
    taken_on = _tool(
        owner,
        upstream,
        "manage_task",
        method="create",
        folder=folder_name,
        task={"title": f"Hand over {tag}", "assignee": "me"},
    )
    assert taken_on.get("assignee") == owner.name, (
        f"the same new task with an active assignee was refused too: {taken_on}"
    )


def test_the_task_tools_are_offered_only_with_tasks_on(admin, make_user, upstream, preserve):
    preserve("admin_config")
    person = make_user()
    _set_config(admin, ENABLE_TASKS=True, ENABLE_FOLDERS=True)
    with person.client() as client:
        offered = offered_tools(client, upstream)
    assert TASK_TOOLS <= offered, f"with Tasks on the model is not offered {TASK_TOOLS - offered}"

    _set_config(admin, ENABLE_TASKS=False)
    with person.client() as client:
        offered = offered_tools(client, upstream)
    assert not TASK_TOOLS & offered, (
        f"with Tasks off the model is still offered {TASK_TOOLS & offered}"
    )


def _archive_user(admin: Actor, account: Actor) -> int:
    with admin.client() as client:
        archived = _ok(client.post(f"/api/v1/users/{account.id}/archive"))
    assert archived["archived_at"] is not None, archived
    return archived["archived_at"]


def test_archived_and_pending_users_cannot_be_assigned_while_existing_archived_assignee_stays(
    admin, crew, make_user
):
    owner, _, writer, _ = crew
    pending_user = make_user(role="pending")
    folder_id = _folder(owner)
    target_folder = _folder(owner)
    shared_grants = [
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
        grant("user", pending_user.id, "read"),
        grant("user", pending_user.id, "write"),
    ]
    _share(owner, folder_id, shared_grants)
    _share(owner, target_folder, shared_grants)

    tag = _tag()
    existing = _task(owner, folder_id, f"Already assigned {tag}", assignee_id=writer.id)
    unassigned = _task(owner, folder_id, f"Open task {tag}")
    _archive_user(admin, writer)

    assert _active_assignee_ids(owner, folder_id) == [owner.id], (
        "assignee picker still offers an archived or pending user (#36241)"
    )
    assert pending_user.id not in _assignee_ids(owner, folder_id), (
        "the folder's assignee list contains a pending user (#36241)"
    )

    for ineligible, label in ((writer, "archived"), (pending_user, "pending")):
        created = _create(owner, folder_id, f"New for {label} {tag}", assignee_id=ineligible.id)
        assert created.status_code == 400, (
            f"a task was created assigned to an {label} user (#36241): {created.text}"
        )
        updated = _update(owner, unassigned["id"], assignee_id=ineligible.id)
        assert updated.status_code == 400, (
            f"a task was updated to assign an {label} user (#36241): {updated.text}"
        )
    assert _read(owner, unassigned["id"])["assignee_id"] is None

    edited = _ok(
        _update(owner, existing["id"], title=f"Still assigned {tag}", status="in_progress")
    )
    assert (edited["title"], edited["status"], edited["assignee_id"]) == (
        f"Still assigned {tag}",
        "in_progress",
        writer.id,
    ), f"editing other fields dropped the existing archived assignee: {edited}"

    moved = _ok(_update(owner, existing["id"], folder_id=target_folder))
    assert moved["assignee_id"] is None and moved["assignee"] is None, (
        f"moving a task kept its archived assignee (#36241): {moved}"
    )


def test_an_archived_assignee_stays_on_their_tasks_marked_archived_and_teammates_can_hand_them_on(
    admin, crew, make_user
):
    owner, _, _, _ = crew
    tag = _tag()
    archived_assignee = make_user(name=f"Aaron Archived {tag}")
    archived_without_tasks = make_user(name=f"Alex Unassigned {tag}")
    teammate = make_user(name=f"Zara Active {tag}")
    folder_id = _folder(owner)
    _share(
        owner,
        folder_id,
        [
            grant("user", person.id, permission)
            for person in (archived_assignee, archived_without_tasks, teammate)
            for permission in ("read", "write")
        ],
    )
    held_by_archived = _task(
        owner, folder_id, f"Held by archived {tag}", assignee_id=archived_assignee.id
    )
    held_by_teammate = _task(owner, folder_id, f"Held by active {tag}", assignee_id=teammate.id)
    archived_at = _archive_user(admin, archived_assignee)
    _archive_user(admin, archived_without_tasks)

    listed_people = _assignee_entries(teammate, folder_id)
    offered = [person["id"] for person in listed_people if not person.get("archived_at")]
    assert sorted(offered) == sorted([teammate.id, owner.id]), (
        "the assignee picker does not offer exactly the active writers "
        f"(#36241, #36271): {listed_people}"
    )
    # Without a search the folder's Assignee filter also gets the archived people still holding
    # its tasks, marked archived (#36358); an archived person without tasks never shows up.
    marked = {
        person["id"]: person["archived_at"] for person in listed_people if person.get("archived_at")
    }
    assert marked == {archived_assignee.id: archived_at}, (
        "the assignee list does not return exactly the archived person who holds a task, "
        f"marked archived (#36358): {listed_people}"
    )
    for query in (f"Aaron Archived {tag}", f"Alex Unassigned {tag}"):
        searched = _assignee_entries(teammate, folder_id, query)
        assert searched == [], f"searching the assignee picker finds an archived user: {searched}"
    searched_active = _assignee_entries(teammate, folder_id, f"Zara Active {tag}")
    assert [person["id"] for person in searched_active] == [teammate.id], (
        f"searching the assignee picker does not find an active writer: {searched_active}"
    )

    # The Tasks view builds its Assignee filter and board columns from these assignees.
    listed = {task["id"]: task for task in _listed(teammate, folder_id=folder_id)}
    assert set(listed) == {held_by_archived["id"], held_by_teammate["id"]}, (
        f"the folder's task list is not the two tasks made in it: {listed}"
    )
    shown = listed[held_by_archived["id"]]["assignee"]
    assert (shown["id"], shown.get("archived_at")) == (archived_assignee.id, archived_at), (
        "the folder's task list no longer shows the archived assignee marked archived, so the "
        f"Assignee filter cannot offer them (#36271): {listed[held_by_archived['id']]}"
    )
    assert listed[held_by_teammate["id"]]["assignee"]["archived_at"] is None, (
        f"an active assignee is marked archived: {listed[held_by_teammate['id']]}"
    )
    opened = _read(teammate, held_by_archived["id"])
    assert opened["assignee"]["archived_at"] == archived_at, (
        f"the task's own page does not mark its assignee archived (#36271): {opened}"
    )

    assert _listed_ids(teammate, folder_id=folder_id, assignee_id=archived_assignee.id) == [
        held_by_archived["id"]
    ], "filtering the folder's tasks by the archived assignee does not find their task (#36271)"
    handed_on = _ok(_update(teammate, held_by_archived["id"], assignee_id=teammate.id))
    assert (handed_on["assignee_id"], handed_on["assignee"].get("archived_at")) == (
        teammate.id,
        None,
    ), f"a teammate could not take over the archived assignee's task: {handed_on}"
    assert _listed_ids(teammate, folder_id=folder_id, assignee_id=archived_assignee.id) == [], (
        "the archived assignee still holds the task a teammate took over"
    )
