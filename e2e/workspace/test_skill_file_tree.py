"""Journey: a skill's file tree in the skill editor, from the first file to a saved edit.

A new skill is written in Workspace > Skills > Create: SKILL.md in the code editor and a second
file made with the file list's Actions > New File; Save & Create stores both and opens the saved
skill. Opening a saved skill lists its files with folders collapsed; a person edits a file, renames
one from its row menu, deletes another after confirming and saves with a description of the
change, which the server keeps as a new version with that message. A picture added with Actions >
Upload is saved with its bytes and shown as a picture. Files and a folder dragged from the computer
over the open file show "Drop to upload" and are saved like uploaded ones, leaving the open file's
text as it was, and a file over 10 MiB is refused with the same reason as Upload gives. In
SKILL.md's preview a link to another file of the skill opens that file. When the skill was saved
in another tab meanwhile, Save warns that a newer version exists and keeps the draft, and Reload
latest shows the other tab's work.
A revision written in a file's Compare revision view and applied to the draft is what Save stores
for that file, and the file's Copy puts the open file on the clipboard. Files selected with a
Shift-click are deselected by Escape and by a click on the empty part of the file list, after
which a click opens a file again (open-webui/open-webui#34690, fix PR #34691); Escape that closes
the delete question or a row's menu leaves the selection alone.

Discriminates: passes on the dev 178de3666 build. In a frontend copy, an editor that sends only
SKILL.md on create turns the create test red; one whose save keeps a renamed file under its old
name as well, or one that does not send deletions, turns the rename and delete test red; an upload
sent as text turns the upload test red; a preview that leaves relative links alone turns the
preview test red; and an editor that does not show a version conflict turns the conflict test
red. The compare and copy tests pass on the dev 3b8205505 build; a build of it whose Apply to draft
keeps the original turns the compare test red, and one whose Copy copies the file's saved content
turns the copy test red. The drop test passes on the dev 58fb2453b build (the drop came in with
e5aa83b84); a build of it whose skill editor takes no drop turns it red at "Drop to upload".
The selection test passes on a build of the fix and fails on the dev
d74882eee build, whose skill editor matches dev 58fb2453b (both files still selected after Escape).
"""

from __future__ import annotations

import base64
import re

import pytest
from playwright.sync_api import Page, expect

from harness.skill_files import (
    create,
    current,
    delete_skills_of,
    files,
    history,
    new_id,
    read,
    save,
    skill_md,
)
from utils.clipboard import read_text
from utils.computer_drag import drag_from_the_computer, drop
from utils.skill_editor import actions, code_editor, file_row, open_row, replace_text, row_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def owner(make_user):
    """A fresh admin; the skills it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    delete_skills_of(account)


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _open_skill(page: Page, skill_id: str) -> None:
    target = f"/workspace/skills/edit?id={skill_id}"
    if not page.url.endswith(target):
        page.goto(target)
    expect(code_editor(page)).to_be_visible()


def _save(page: Page, message: str = "") -> None:
    if message:
        page.get_by_role("textbox", name="Commit message").fill(message)
    page.get_by_role("button", name="Save", exact=True).click()


def _tide_skill(owner) -> dict:
    skill_id = new_id("tides")
    return create(
        owner,
        {
            "SKILL.md": skill_md(skill_id, "Read [the tables](references/tables.md) first."),
            "references/tables.md": "High water at noon.\n",
            "references/charts.md": "Charts live here.\n",
        },
        skill_id=skill_id,
        name=f"Tides {skill_id}",
    )


def test_a_new_skill_is_saved_with_a_second_file_made_in_the_editor(page_for, owner):
    skill_id = new_id("knots")
    page = page_for(owner, path="/workspace/skills/create")
    editor = page.get_by_role("main")
    editor.get_by_placeholder("Skill Name").fill(skill_id)
    expect(code_editor(page)).to_be_visible()
    replace_text(page, skill_md(skill_id, "Use the knot book."))

    actions(page, "New File")
    page.get_by_role("textbox", name="File name").fill("references/bowline.md")
    page.get_by_role("textbox", name="File name").press("Enter")
    expect(page.get_by_title("references/bowline.md", exact=True)).to_be_visible()
    replace_text(page, "Rabbit out of the hole.\n")
    page.get_by_role("button", name="Save & Create").click()

    expect(page).to_have_url(re.compile(rf"/workspace/skills/edit\?id={skill_id}$"))
    assert set(files(owner, skill_id)) == {"SKILL.md", "references/bowline.md"}
    assert read(owner, skill_id, "references/bowline.md") == b"Rabbit out of the hole.\n"
    assert b"Use the knot book." in read(owner, skill_id, "SKILL.md")


def test_an_edit_a_rename_and_a_delete_are_saved_as_one_version(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_skill(page, skill["id"])

    open_row(page, "references")
    open_row(page, "tables.md")
    expect(page.get_by_title("references/tables.md", exact=True)).to_be_visible()
    expect(code_editor(page)).to_contain_text("High water at noon.")
    replace_text(page, "High water at one.\n")
    row_menu(page, "tables.md", "Rename")
    rename = page.get_by_role("main").locator("input:focus")
    expect(rename).to_have_value("tables.md")
    rename.fill("tide-tables.md")
    rename.press("Enter")
    row_menu(page, "charts.md", "Delete")
    page.get_by_role("button", name="Confirm").click()
    expect(file_row(page, "charts.md")).to_have_count(0)
    _save(page, "Tidy the references")

    expect(page.get_by_text("Skill updated successfully")).to_be_visible()
    assert set(files(owner, skill["id"])) == {"SKILL.md", "references/tide-tables.md"}
    assert read(owner, skill["id"], "references/tide-tables.md") == b"High water at one.\n"
    versions = history(owner, skill["id"])
    assert len(versions) == 2
    assert "Tidy the references" in {entry["commit_message"] for entry in versions}


def test_an_uploaded_picture_is_saved_with_its_bytes_and_shown(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_skill(page, skill["id"])

    page.get_by_role("main").get_by_label("Actions", exact=True).click()
    with page.expect_file_chooser() as chooser:
        page.get_by_role("menuitem", name="Upload", exact=True).click()
    chooser.value.set_files(files=[{"name": "flag.png", "mimeType": "image/png", "buffer": PNG}])
    open_row(page, "flag.png")
    expect(page.get_by_role("img", name="flag.png")).to_be_visible()
    _save(page)

    expect(page.get_by_text("Skill updated successfully")).to_be_visible()
    assert read(owner, skill["id"], "flag.png") == PNG


def test_files_and_a_folder_dropped_on_the_editor_are_saved_like_uploads(page_for, owner, tmp_path):
    skill = _tide_skill(owner)
    instructions = read(owner, skill["id"], "SKILL.md")
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_skill(page, skill["id"])
    picture = tmp_path / "flag.png"
    picture.write_bytes(PNG)
    charts = tmp_path / "harbour"
    charts.mkdir()
    (charts / "chart.md").write_text("Harbour chart.\n")
    oversized = tmp_path / "soundings.bin"
    oversized.write_bytes(b"\0" * (10 * 1024 * 1024 + 1))

    held = drag_from_the_computer(page, code_editor(page), picture, charts)
    expect(
        page.get_by_role("main").get_by_role("status").filter(has_text="Drop to upload")
    ).to_be_visible()
    drop(held)
    expect(file_row(page, "flag.png")).to_be_visible()
    expect(file_row(page, "harbour")).to_be_visible()
    expect(page.get_by_text("Drop to upload")).to_have_count(0)
    drop(drag_from_the_computer(page, code_editor(page), oversized))
    expect(page.get_by_text("Files must be at most 10 MiB")).to_be_visible()
    _save(page)

    expect(page.get_by_text("Skill updated successfully")).to_be_visible()
    saved = set(files(owner, skill["id"]))
    assert saved == {
        "SKILL.md",
        "flag.png",
        "harbour/chart.md",
        "references/tables.md",
        "references/charts.md",
    }, f"the skill saved {sorted(saved)} after the drop"
    assert read(owner, skill["id"], "flag.png") == PNG
    assert read(owner, skill["id"], "harbour/chart.md") == b"Harbour chart.\n"
    assert read(owner, skill["id"], "SKILL.md") == instructions, "the drop changed SKILL.md's text"


def test_a_link_in_the_preview_opens_the_linked_file(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_skill(page, skill["id"])

    page.get_by_role("main").get_by_role("button", name="Preview").click()
    page.get_by_role("main").get_by_role("link", name="the tables").click()

    expect(page.get_by_title("references/tables.md", exact=True)).to_be_visible()
    expect(code_editor(page)).to_contain_text("High water at noon.")


def test_a_save_after_another_tab_saved_keeps_the_draft_and_offers_the_latest(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_skill(page, skill["id"])
    # another tab saves first
    other = save(
        owner,
        skill,
        [{"op": "put", "path": "references/tables.md", "content": "From the other tab.\n"}],
    )
    assert other.status_code == 200, other.text

    open_row(page, "references")
    open_row(page, "tables.md")
    expect(page.get_by_title("references/tables.md", exact=True)).to_be_visible()
    expect(code_editor(page)).to_contain_text("High water at noon.")
    replace_text(page, "From this tab.\n")
    _save(page)

    expect(
        page.locator("[aria-live]").filter(has_text="This skill has a newer version")
    ).to_have_count(1)
    conflict = page.get_by_text("This skill has a newer version").and_(
        page.locator(":not([aria-live])")
    )
    expect(conflict).to_be_visible()
    expect(code_editor(page)).to_contain_text("From this tab.")
    assert read(owner, skill["id"], "references/tables.md") == b"From the other tab.\n"
    page.get_by_role("button", name="Reload latest").click()
    page.get_by_role("button", name="Confirm").click()
    expect(conflict).to_have_count(0)
    expect(code_editor(page)).to_contain_text("Read [the tables]")
    open_row(page, "references")
    open_row(page, "tables.md")
    expect(code_editor(page)).to_contain_text("From the other tab.")
    assert current(owner, skill["id"])["version_id"] == other.json()["version_id"]


def _open_tables(page: Page, skill: dict) -> None:
    _open_skill(page, skill["id"])
    open_row(page, "references")
    open_row(page, "tables.md")
    expect(page.get_by_title("references/tables.md", exact=True)).to_be_visible()
    expect(code_editor(page)).to_contain_text("High water at noon.")


def test_a_revision_applied_from_compare_revision_is_saved_in_the_file(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill['id']}")
    _open_tables(page, skill)

    page.get_by_role("main").get_by_role("button", name="Compare revision").click()
    compare = page.get_by_role("dialog", name="Compare revision")
    expect(compare.get_by_role("textbox", name="Original")).to_have_text("High water at noon.")
    compare.get_by_role("textbox", name="Proposed revision").click()
    page.keyboard.insert_text("High water at two.\n")
    compare.get_by_role("button", name="Apply to draft").click()

    expect(compare).to_have_count(0)
    expect(code_editor(page)).to_contain_text("High water at two.")
    _save(page)
    expect(page.get_by_text("Skill updated successfully")).to_be_visible()
    assert read(owner, skill["id"], "references/tables.md") == b"High water at two.\n"
    assert b"Read [the tables]" in read(owner, skill["id"], "SKILL.md")


def test_copy_puts_the_open_file_on_the_clipboard(page_for, owner):
    skill = _tide_skill(owner)
    page = page_for(
        owner,
        path=f"/workspace/skills/edit?id={skill['id']}",
        permissions=["clipboard-read", "clipboard-write"],
    )
    _open_tables(page, skill)
    replace_text(page, "High water at three.\n")

    page.get_by_role("main").get_by_role("button", name="Copy content").click()

    expect(page.get_by_text("Copied to clipboard")).to_be_visible()
    copied = read_text(page)
    assert copied == "High water at three.\n", f"Copy put {copied!r} on the clipboard"


def _shift_click(page: Page, name: str) -> None:
    file_row(page, name).get_by_text(name, exact=True).click(modifiers=["Shift"])


@pytest.mark.regression
def test_escape_and_a_click_on_empty_space_clear_the_selected_files(page_for, owner):
    skill_id = new_id("ropes")
    files = {"SKILL.md": skill_md(skill_id, "Coil it."), "hemp.md": "", "nylon.md": "Nylon rope.\n"}
    create(owner, files, skill_id=skill_id)
    page = page_for(owner, path=f"/workspace/skills/edit?id={skill_id}")
    _open_skill(page, skill_id)
    checked = page.get_by_role("main").get_by_role("checkbox", checked=True)

    _shift_click(page, "hemp.md")
    _shift_click(page, "nylon.md")
    expect(checked).to_have_count(2)
    page.get_by_role("main").get_by_role("button", name="Delete selected").click()
    expect(page.get_by_text("Delete selected files?")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_text("Delete selected files?")).to_have_count(0)
    expect(checked, "Escape on the delete question kept the selection").to_have_count(2)
    file_row(page, "hemp.md").hover()
    file_row(page, "hemp.md").get_by_label("More", exact=True).click()
    expect(page.get_by_role("menuitem", name="Rename", exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_role("menuitem", name="Rename", exact=True)).to_have_count(0)
    expect(checked, "Escape on a row's menu kept the selection").to_have_count(2)

    page.keyboard.press("Escape")
    expect(checked, "files still selected after Escape").to_have_count(0)

    _shift_click(page, "hemp.md")
    expect(checked).to_have_count(1)
    last_row = file_row(page, "SKILL.md").bounding_box()
    page.mouse.click(last_row["x"] + 20, last_row["y"] + last_row["height"] + 80)
    expect(checked, "files still selected after a click below the list").to_have_count(0)
    open_row(page, "nylon.md")
    expect(code_editor(page), "a click opens a file again").to_contain_text("Nylon rope.")
