"""Journey: tasks on a folder's page, on the Tasks page and on a task's own page.

With Tasks on (Admin Settings > Features > Tasks), the user menu offers Tasks and a folder's page
has a Tasks tab; with them off neither shows and the Tasks page shows only the permission message.
On the folder's Tasks tab an empty folder says so; New task opens a dialog whose task is listed
under To do once created, and still after a reload. A row opens the task's page, where the title
is renamed in place and the status picked from the rail, and More > Delete takes the task away
after a confirmation and returns to the folder. The Tasks page lists under Assigned what others
gave the account and under Created what it made. A member of a folder shared for reading sees a
task's page without anything to edit; a stranger is told the task is gone. A task changed by
someone else changes in an open list without a reload. The folder delete dialog says how many
tasks go with the folder. New Chat on a task opens a chat tab in its folder with the task in the
message box, and the chat is then listed on the task; a reading member's task page offers no New
Chat. A task whose assignee was archived shows
them as Archived, the Assignee filter still finds their tasks, and on the board grouped by assignee
their column says Archived and takes no new task, while a teammate can take their tasks over
(#36271). The values behind these steps are pinned by the integration twin,
integration/tasks/test_tasks.py.

Known bug (dev 22fbeabe5, from 7de92922f): the folder owner gets no Delete for a task a member
created, though the server lets them delete it
(`test_the_folder_owner_may_delete_a_task_a_member_created`, #35708).

Discriminates: journey, no fix. On dev 22fbeabe5 everything else passes, three runs in a row. In
backend copies of it: task access always granted turned the stranger test red; Assigned to me
ignored turned the Tasks page test red; task changes never sent to open pages turned the live list
test red; the folder task count always 0 turned the folder delete dialog test red; the app config
always offering Tasks turned the switch test red; the delete route keeping the task turned the
create, rename and delete journey red. The archived assignee test passes on dev 40dfd56cc and fails
on 378c08e8d, the commit before e4a0054f7 (#36271), at each of its three checks with the ones
before it left out: the task shows no Archived label, the Assignee filter leaves the archived
assignee out and a task dropped on their board column is sent to the server.
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from utils.chat_ui import chat_input
from utils.page_tabs import expect_no_permission

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TASKS = "/api/v1/tasks"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
FOLDER_SHARING = {"sharing": {"folders": True}}
GONE = "This task was deleted, or you no longer have access to it."


def _ok(response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _switch_tasks(admin: Actor, on: bool) -> None:
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        saved = _ok(client.post(ADMIN_CONFIG, json={**current, "ENABLE_TASKS": on}))
    assert saved["ENABLE_TASKS"] is on, f"the Tasks switch did not take: {saved}"


@pytest.fixture
def tasks_on(admin, preserve):
    preserve("admin_config")
    _switch_tasks(admin, True)


@pytest.fixture
def crew(admin, make_user, tasks_on):
    """A folder owner allowed to share folders, a reading and a writing member, and a stranger."""
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], FOLDER_SHARING)
    return owner, reader, writer, stranger


def _tag() -> str:
    return uuid.uuid4().hex[:6]


def _folder(owner: Actor, name: str) -> str:
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json={"name": name, "parent_id": None}))["id"]


def _shared_folder(owner: Actor, name: str, reader: Actor, writer: Actor) -> str:
    folder_id = _folder(owner, name)
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
            )
        )
    return folder_id


def _task(actor: Actor, folder_id: str, title: str, **fields) -> dict:
    with actor.client() as client:
        return _ok(
            client.post(f"{TASKS}/create", json={"folder_id": folder_id, "title": title, **fields})
        )


def _stored(actor: Actor, task_id: str) -> dict | None:
    with actor.client() as client:
        found = client.get(f"{TASKS}/id/{task_id}")
    return found.json() if found.status_code == 200 else None


def _wait_stored(actor: Actor, task_id: str, field: str, value) -> dict:
    deadline = time.monotonic() + 10
    stored = _stored(actor, task_id)
    while (stored or {}).get(field) != value and time.monotonic() < deadline:
        time.sleep(0.2)
        stored = _stored(actor, task_id)
    assert (stored or {}).get(field) == value, (
        f"the task's {field} was not saved as {value!r}: {(stored or {}).get(field)!r}"
    )
    return stored


def _folder_tasks(actor: Actor, folder_id: str) -> list[dict]:
    with actor.client() as client:
        return _ok(client.get(f"{TASKS}/", params={"folder_id": folder_id}))["tasks"]


def _open_user_menu(page: Page) -> Locator:
    page.get_by_role("navigation", name="Chat history").get_by_label("User menu").click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Settings")).to_be_visible()
    return menu


def _folder_tabs(page: Page) -> Locator:
    return page.get_by_role("tablist", name="Folder", exact=True)


def _open_folder_tasks(page: Page, folder_id: str, navigate: bool = True) -> None:
    if navigate:
        page.goto(f"/folders/{folder_id}")
    tab = _folder_tabs(page).get_by_role("tab", name="Tasks", exact=True)
    tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")


def _task_row(page: Page, title: str, group: str | None = None) -> Locator:
    """The list row of the task titled `title`, inside the group list named `group` if given."""
    scope = page.get_by_role("list", name=group, exact=True) if group else page
    return scope.get_by_role("listitem").filter(has=page.get_by_text(title, exact=True))


def _create_in_dialog(page: Page, title: str) -> None:
    # the toolbar's New task, and on an empty list the one under the message, carry the same name
    page.get_by_role("button", name="New task", exact=True).first.click()
    dialog = page.get_by_role("dialog", name="New task")
    box = dialog.get_by_role("textbox", name="Task title")
    expect(box).to_be_focused()
    page.wait_for_timeout(1000)  # bounded: the cursor must not move on a moment after opening
    page.keyboard.type(title)
    expect(box, "a title typed after the dialog opened missed Task title").to_have_value(title)
    dialog.get_by_role("button", name="Create task", exact=True).click()
    expect(dialog).to_be_hidden()


def test_the_tasks_switch_shows_tasks_in_the_menu_and_the_folder_only_when_on(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    _switch_tasks(admin, False)
    person = make_user()
    folder_id = _folder(person, f"Switch {_tag()}")
    page = page_for(person, path=f"/folders/{folder_id}")

    expect(_folder_tabs(page).get_by_role("tab", name="Overview", exact=True)).to_be_visible()
    expect(_folder_tabs(page).get_by_role("tab", name="Tasks", exact=True)).to_have_count(0)
    menu = _open_user_menu(page)
    expect(menu.get_by_role("menuitem", name="Tasks", exact=True)).to_have_count(0)
    page.keyboard.press("Escape")
    page.goto("/tasks")
    expect_no_permission(page, "/tasks")
    expect(page.get_by_role("tab", name="Assigned", exact=True)).to_have_count(0)

    _switch_tasks(admin, True)
    page = page_for(person, path=f"/folders/{folder_id}")
    expect(_folder_tabs(page).get_by_role("tab", name="Tasks", exact=True)).to_be_visible()
    menu = _open_user_menu(page)
    menu.get_by_role("menuitem", name="Tasks", exact=True).click()
    expect(page).to_have_url(re.compile(r"/tasks$"))
    expect(page.get_by_role("tab", name="Assigned", exact=True)).to_be_visible()
    expect(page.get_by_role("tab", name="Created", exact=True)).to_be_visible()


def test_a_task_is_made_on_the_folder_page_then_renamed_moved_on_and_deleted(
    page_for, make_user, tasks_on
):
    """Red on dev since 3a260eaf0 (open-webui/open-webui#36391): the New task dialog moves the
    cursor from Task title to the description a moment after it opens."""
    owner = make_user()
    tag = _tag()
    folder_id = _folder(owner, f"Kitchen {tag}")
    page = page_for(owner, path=f"/folders/{folder_id}")
    _open_folder_tasks(page, folder_id, navigate=False)
    expect(page.get_by_text("No tasks yet", exact=True)).to_be_visible()
    expect(page.get_by_text("Tasks in this folder will show up here.", exact=True)).to_be_visible()

    title = f"Fix the tap {tag}"
    _create_in_dialog(page, title)
    expect(_task_row(page, title, "To do")).to_be_visible()
    [stored] = _folder_tasks(owner, folder_id)
    assert (stored["title"], stored["status"], stored["number"]) == (title, "todo", 1)
    page.reload()
    _folder_tabs(page).get_by_role("tab", name="Tasks", exact=True).click()
    row = _task_row(page, title, "To do")
    expect(row).to_contain_text("#1")

    row.get_by_text(title, exact=True).click()
    expect(page).to_have_url(re.compile(rf"/tasks/{stored['id']}$"))
    box = page.get_by_role("textbox", name="Task title")
    expect(box).to_have_value(title)
    renamed = f"Replace the tap {tag}"
    box.fill(renamed)
    box.press("Enter")
    _wait_stored(owner, stored["id"], "title", renamed)

    page.get_by_role("button", name=f"Status for {renamed}: To do").click()
    page.get_by_role("menuitemradio", name="In progress").click()
    expect(page.get_by_role("button", name=f"Status for {renamed}: In progress")).to_be_visible()
    _wait_stored(owner, stored["id"], "status", "in_progress")

    page.get_by_role("tabpanel").get_by_role("button", name="More", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name="Delete").click()
    dialog = page.get_by_role("dialog", name="Delete task?")
    expect(dialog).to_contain_text("#1")
    dialog.get_by_role("button", name="Confirm").click()
    expect(page).to_have_url(re.compile(rf"/folders/{folder_id}"))
    assert _stored(owner, stored["id"]) is None, "the task was not deleted"
    _open_folder_tasks(page, folder_id)
    expect(page.get_by_text("No tasks yet", exact=True)).to_be_visible()
    expect(page.get_by_text(renamed, exact=True)).to_have_count(0)


def test_the_tasks_page_lists_what_was_assigned_to_me_and_what_i_created(page_for, crew):
    owner, reader, writer, _ = crew
    tag = _tag()
    folder_name = f"Garden {tag}"
    folder_id = _shared_folder(owner, folder_name, reader, writer)
    handed_over = _task(owner, folder_id, f"Mow the lawn {tag}", assignee_id=writer.id)
    _task(owner, folder_id, f"Water the roses {tag}")

    page = page_for(writer, path="/tasks")
    assigned = page.get_by_role("tab", name="Assigned", exact=True)
    assigned.click()
    expect(assigned).to_have_attribute("aria-selected", "true")
    row = _task_row(page, handed_over["title"])
    expect(row).to_be_visible()
    expect(row).to_contain_text(folder_name)
    expect(page.get_by_text(f"Water the roses {tag}", exact=True)).to_have_count(0)

    page.get_by_role("tab", name="Created", exact=True).click()
    expect(page.get_by_text("Tasks you create will show up here.", exact=True)).to_be_visible()
    expect(page.get_by_text(handed_over["title"], exact=True)).to_have_count(0)

    page = page_for(owner, path="/tasks")
    page.get_by_role("tab", name="Created", exact=True).click()
    expect(_task_row(page, handed_over["title"])).to_be_visible()
    expect(_task_row(page, f"Water the roses {tag}")).to_be_visible()


def test_a_reading_member_sees_a_task_read_only_and_a_stranger_sees_it_gone(page_for, crew):
    owner, reader, writer, stranger = crew
    tag = _tag()
    folder_id = _shared_folder(owner, f"Shared {tag}", reader, writer)
    task = _task(owner, folder_id, f"Plan the trip {tag}", description=f"book trains {tag}")

    page = page_for(reader, path=f"/tasks/{task['id']}")
    expect(page.get_by_role("heading", name=task["title"])).to_be_visible()
    expect(page.get_by_text(f"book trains {tag}")).to_be_visible()
    expect(page.get_by_role("textbox", name="Task title")).to_have_count(0)
    expect(
        page.get_by_role("tabpanel").get_by_role("button", name="More", exact=True)
    ).to_have_count(0)
    expect(page.get_by_role("heading", name="Chats", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="New Chat", exact=True)).to_have_count(0)
    expect(page.get_by_role("button", name=re.compile(r"^Status for "))).to_have_count(0)

    page = page_for(stranger, path=f"/tasks/{task['id']}")
    expect(page.get_by_text(GONE, exact=True)).to_be_visible()
    expect(page.get_by_text(task["title"])).to_have_count(0)


def test_the_folder_owner_may_delete_a_task_a_member_created(page_for, crew):
    """Known bug, see issue #35708: dev 7de92922f offers Delete only to the task's creator and
    admins, while the folder owner may delete it over the API."""
    owner, reader, writer, _ = crew
    folder_id = _shared_folder(owner, f"Team {_tag()}", reader, writer)
    task = _task(writer, folder_id, f"Member's task {_tag()}")

    page = page_for(owner, path=f"/tasks/{task['id']}")
    expect(page.get_by_role("textbox", name="Task title")).to_have_value(task["title"])
    page.get_by_role("tabpanel").get_by_role("button", name="More", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name="Delete").click()
    page.get_by_role("dialog", name="Delete task?").get_by_role("button", name="Confirm").click()
    expect(page).to_have_url(re.compile(rf"/folders/{folder_id}"))
    assert _stored(owner, task["id"]) is None, "the folder owner could not delete the task"


def test_a_change_by_someone_else_shows_in_an_open_task_list(page_for, crew):
    owner, reader, writer, _ = crew
    tag = _tag()
    folder_id = _shared_folder(owner, f"Live {tag}", reader, writer)
    task = _task(owner, folder_id, f"Before {tag}")
    page = page_for(owner, path=f"/folders/{folder_id}")
    _open_folder_tasks(page, folder_id, navigate=False)
    expect(_task_row(page, task["title"], "To do")).to_be_visible()

    with writer.client() as client:
        _ok(
            client.post(
                f"{TASKS}/id/{task['id']}/update",
                json={"title": f"After {tag}", "status": "in_progress"},
            )
        )
    expect(_task_row(page, f"After {tag}", "In progress")).to_be_visible()
    expect(page.get_by_text(task["title"], exact=True)).to_have_count(0)
    made = _task(writer, folder_id, f"Added by the member {tag}")
    expect(_task_row(page, made["title"], "To do")).to_be_visible()


def test_the_folder_delete_dialog_says_how_many_tasks_go_with_it(page_for, make_user, tasks_on):
    owner = make_user()
    tag = _tag()
    folder_id = _folder(owner, f"Moving out {tag}")
    with owner.client() as client:
        subfolder_id = _ok(
            client.post("/api/v1/folders/", json={"name": f"Boxes {tag}", "parent_id": folder_id})
        )["id"]
    for title in ("Pack books", "Pack plates"):
        _task(owner, folder_id, f"{title} {tag}")
    _task(owner, subfolder_id, f"Label boxes {tag}")

    page = page_for(owner, path=f"/folders/{folder_id}")
    page.get_by_label("Folder options").click()
    page.get_by_role("menuitem", name="Delete", exact=True).click()
    dialog = page.get_by_role("dialog", name="Delete folder?")
    expect(dialog.get_by_text("3 tasks in this folder will be deleted too.")).to_be_visible()


def test_a_chat_started_from_a_task_is_listed_on_it(page_for, make_user, upstream, tasks_on):
    """New Chat on a task opens a chat tab in the task's folder with the task's number, title and
    description in the message box. The chat sent from it is listed on the task, linked to it."""
    owner = make_user()
    tag = _tag()
    folder_id = _folder(owner, f"Research {tag}")
    task = _task(owner, folder_id, f"Compare databases {tag}", description="sqlite or postgres")
    page = page_for(owner, path=f"/tasks/{task['id']}")
    expect(
        page.get_by_text("Start a chat to work on this task with a model or an agent.")
    ).to_be_visible()

    page.get_by_role("button", name="New Chat", exact=True).click()
    expect(page).to_have_url(re.compile(rf"/folders/{folder_id}$"))
    box = chat_input(page)
    expect(box).to_contain_text(f"#1 {task['title']}")
    expect(box).to_contain_text("sqlite or postgres")
    prompt = f"#1 {task['title']}\n\nsqlite or postgres"
    upstream.queue(reply.text(f"Both work {tag}", match=reply.answering(prompt)))
    box.click()
    page.keyboard.press("Enter")

    deadline = time.monotonic() + 30
    with owner.client() as client:
        chats = _ok(client.get(f"{TASKS}/id/{task['id']}/chats"))
        while not chats and time.monotonic() < deadline:
            time.sleep(0.3)
            chats = _ok(client.get(f"{TASKS}/id/{task['id']}/chats"))
    assert len(chats) == 1, "the chat started from the task is not linked to it"

    page.goto(f"/tasks/{task['id']}")
    expect(page.get_by_role("textbox", name="Task title")).to_have_value(task["title"])
    chat_link = page.get_by_role("tabpanel").get_by_role("link").filter(has_text=chats[0]["title"])
    expect(chat_link).to_be_visible()
    expect(chat_link).to_have_attribute("href", f"/c/{chats[0]['id']}")


def _archive(admin: Actor, account: Actor) -> None:
    with admin.client() as client:
        archived = _ok(client.post(f"/api/v1/users/{account.id}/archive"))
    assert archived["archived_at"] is not None, archived


def _board_by_assignee(page: Page) -> Locator:
    options = page.get_by_role("button", name="Display options", exact=True)
    options.click()
    page.get_by_role("menuitemradio", name="Board", exact=True).click()
    columns = page.get_by_role("menu").get_by_role("menuitem", name=re.compile("^Columns"))
    columns.hover()
    page.get_by_role("menuitemradio", name="Assignee", exact=True).click()
    expect(columns).to_contain_text("Assignee")
    # a pick closes only its submenu; the button closes Display options
    options.click()
    expect(page.get_by_role("menu")).to_have_count(0)
    return page.get_by_label("Task board", exact=True)


def test_an_archived_assignee_shows_archived_is_found_by_the_filter_and_takes_no_new_tasks(
    page_for, admin, crew, make_user
):
    """#36271: the Assignee filter left out an archived assignee who still had tasks, and the
    board offered their column for new tasks without saying they were archived."""
    owner, _, _, _ = crew
    tag = _tag()
    archived = make_user(name=f"Aaron Archived {tag}")
    teammate = make_user(name=f"Zara Active {tag}")
    folder_id = _folder(owner, f"Handover {tag}")
    grants = [
        grant("user", person.id, permission)
        for person in (archived, teammate)
        for permission in ("read", "write")
    ]
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
            )
        )
    held = _task(owner, folder_id, f"Held by archived {tag}", assignee_id=archived.id)
    taken = _task(owner, folder_id, f"Held by active {tag}", assignee_id=teammate.id)
    unassigned = _task(owner, folder_id, f"Nobody yet {tag}")
    _archive(admin, archived)
    archived_label = f"{archived.name} (Archived)"

    page = page_for(teammate, path=f"/folders/{folder_id}")
    _open_folder_tasks(page, folder_id, navigate=False)
    expect(
        _task_row(page, held["title"]).get_by_role("button", name=f"Assignee: {archived_label}"),
        "#36271: the task does not show its assignee as archived",
    ).to_be_visible()

    filter_button = page.get_by_role("button", name="Filter", exact=True)
    filter_button.click()
    page.get_by_role("menu").get_by_role("menuitem", name="Assignee", exact=True).hover()
    archived_option = page.get_by_role("menuitemcheckbox", name=archived_label, exact=True)
    expect(
        archived_option, "#36271: the Assignee filter leaves out the archived assignee"
    ).to_be_visible()
    archived_option.click()
    filter_button.click()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(_task_row(page, taken["title"])).to_have_count(0)
    expect(_task_row(page, unassigned["title"])).to_have_count(0)
    expect(_task_row(page, held["title"])).to_be_visible()
    page.get_by_role("button", name="Clear filters", exact=True).click()
    expect(_task_row(page, unassigned["title"])).to_be_visible()

    board = _board_by_assignee(page)
    archived_column = board.get_by_role("region", name=archived_label, exact=True)
    teammate_column = board.get_by_role("region", name=teammate.name, exact=True)
    expect(
        archived_column.get_by_role("article"),
        "#36271: the board column of the archived assignee does not say they are archived",
    ).to_have_count(1)
    expect(archived_column).to_contain_text(held["title"])
    expect(teammate_column).to_contain_text(taken["title"])
    card = board.get_by_role("article").filter(has_text=unassigned["title"])
    sent = []
    page.on(
        "request",
        lambda request: (
            sent.append(request.post_data_json)
            if request.method == "POST"
            and request.url.endswith(f"/tasks/id/{unassigned['id']}/update")
            else None
        ),
    )
    card.drag_to(archived_column)
    with page.expect_response(
        lambda response: (
            response.url.endswith(f"/tasks/id/{unassigned['id']}/update")
            and response.request.post_data_json == {"assignee_id": teammate.id}
        )
    ) as saved:
        card.drag_to(teammate_column)
    assert saved.value.status == 200, saved.value.text()
    assert sent == [{"assignee_id": teammate.id}], (
        f"a task dropped on the archived assignee's column was sent to the server: {sent}"
    )
    assert _stored(owner, unassigned["id"])["assignee_id"] == teammate.id
    expect(teammate_column).to_contain_text(unassigned["title"])

    archived_column.get_by_role("button", name=f"Assignee: {archived_label}").click()
    expect(
        page.get_by_role("menuitemradio", name=re.compile(re.escape(teammate.name)))
    ).to_be_visible()
    expect(
        page.get_by_role("menuitemradio", name=re.compile(re.escape(archived.name)))
    ).to_have_count(0)
    page.get_by_role("menuitemradio", name=re.compile(re.escape(teammate.name))).click()
    _wait_stored(owner, held["id"], "assignee_id", teammate.id)
    expect(teammate_column).to_contain_text(held["title"])
    expect(board.get_by_role("region", name=archived_label, exact=True)).to_have_count(0)
