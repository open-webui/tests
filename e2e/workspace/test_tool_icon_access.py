"""Regression: shared workspace tool icons returned 404 to non-admin users, #36513.

Uploading a custom icon in the tool editor stores it as an uploaded file referenced by
`/api/v1/files/<id>/content`. Before the fix for open-webui/open-webui#36513, file access
control did not grant read access through shared workspace tools, so a non-admin user with read
access to a tool saw a broken icon (404 Not Found) in Workspace > Tools. Tool create and update
also accepted any `/api/v1/files/<id>/content` path without checking whether the caller could
read the file or whether it was an allowed image type.

Discriminates: fails on upstream/dev 885dce901c (the reader's Workspace > Tools icon request
returns 404 with naturalWidth 0, and saving a tool pointing at another user's private file or a
non-image file is not refused); passes on the fix branch across five consecutive runs.
"""

from __future__ import annotations

import re
import struct
import uuid
import zlib
from typing import Callable, Iterator

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import grant, make_group
from harness.actors import Actor

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

BLUE = (0, 80, 240)
RED = (220, 30, 30)
TOOLS_USER = {"workspace": {"tools": True}}
SAVE_TIMEOUT_MS = 30_000
FILE_CONTENT_PATTERN = re.compile(r"^/api/v1/files/([^/]+)/content$")

TOOL_SOURCE = '''class Tools:
    async def ping(self) -> str:
        """Return pong."""
        return "pong"
'''

# Returns {complete, naturalWidth, pixel} so a single evaluate checks both load state and colour.
IMAGE_STATE = """(image) => {
    if (!image.complete || !image.naturalWidth) {
        return {complete: image.complete, naturalWidth: image.naturalWidth, pixel: null};
    }
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    const context = canvas.getContext('2d');
    context.drawImage(image, image.naturalWidth / 2, image.naturalHeight / 2, 1, 1, 0, 0, 1, 1);
    const pixel = Array.from(context.getImageData(0, 0, 1, 1).data.slice(0, 3));
    return {complete: true, naturalWidth: image.naturalWidth, pixel};
}"""


def _png(colour: tuple[int, int, int], size: int = 16) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\x00" + bytes(colour) * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _is_near(pixel: list[int] | None, colour: tuple[int, int, int]) -> bool:
    return pixel is not None and all(
        abs(shown - wanted) < 40 for shown, wanted in zip(pixel, colour)
    )


def _wait_for_image_settle(image: Locator, *, expect_colour: tuple[int, int, int]) -> dict:
    """Wait until the icon finishes loading (success or failure), then return its state."""
    expect(image).to_be_visible()
    state = {"complete": False, "naturalWidth": 0, "pixel": None}
    for _ in range(50):
        state = image.evaluate(IMAGE_STATE)
        if state["complete"] and (
            state["naturalWidth"] == 0 or _is_near(state["pixel"], expect_colour)
        ):
            return state
        image.page.wait_for_timeout(100)
    return state


def _upload_file(actor: Actor, filename: str, content: bytes, content_type: str) -> str:
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": (filename, content, content_type)},
        )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


@pytest.fixture
def grant_tools_access(admin) -> Iterator[Callable[..., None]]:
    """Put accounts into a temporary group with `workspace.tools` enabled."""
    group_ids: list[str] = []

    def apply(*accounts: Actor) -> None:
        group_ids.append(make_group(admin, list(accounts), permissions=TOOLS_USER))

    yield apply
    with admin.client() as client:
        for group_id in group_ids:
            client.delete(f"/api/v1/groups/id/{group_id}/delete")


@pytest.fixture
def created_resources(admin) -> Iterator[dict[str, list[str]]]:
    """Track tool and file ids created during a test and delete them on teardown."""
    tracked: dict[str, list[str]] = {"tools": [], "files": []}
    yield tracked
    with admin.client() as client:
        for tool_id in tracked["tools"]:
            client.delete(f"/api/v1/tools/id/{tool_id}/delete")
        for file_id in tracked["files"]:
            client.delete(f"/api/v1/files/{file_id}")


def _create_tool_via_ui(
    page_for,
    owner: Actor,
    name: str,
    colour: tuple[int, int, int],
    tracked: dict[str, list[str]],
) -> tuple[dict, str]:
    """Create a workspace tool with an uploaded custom PNG icon through ToolEditor."""
    page: Page = page_for(owner, path="/workspace/tools/create")
    editor = page.get_by_role("main")

    upload_button = editor.get_by_role("button", name="Upload", exact=True)
    with page.expect_file_chooser() as chooser:
        upload_button.click()
    chooser.value.set_files(
        files=[{"name": "tool-icon.png", "mimeType": "image/png", "buffer": _png(colour)}]
    )
    expect(upload_button.locator("img")).to_have_attribute("src", re.compile(r"^data:image/"))

    editor.get_by_role("textbox", name="Tool Name").fill(name)
    editor.get_by_role("textbox", name="Tool Description").fill("tool with custom icon")
    editor.locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(TOOL_SOURCE)
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()
    expect(page).to_have_url(re.compile(r"/workspace/tools$"), timeout=SAVE_TIMEOUT_MS)

    with owner.client() as client:
        listed = {tool["name"]: tool for tool in client.get("/api/v1/tools/").json()}
        assert name in listed, f"created tool {name!r} missing from list: {sorted(listed)}"
        tool_id = listed[name]["id"]
        tracked["tools"].append(tool_id)
        tool = client.get(f"/api/v1/tools/id/{tool_id}").json()

    icon_url = (tool.get("meta") or {}).get("profile_image_url") or ""
    matched = FILE_CONTENT_PATTERN.match(icon_url)
    assert matched, f"expected uploaded file URL for tool icon, got {icon_url!r}"
    file_id = matched.group(1)
    tracked["files"].append(file_id)
    return tool, file_id


def _create_tool_via_api(
    owner: Actor,
    name: str,
    icon_file_id: str,
    tracked: dict[str, list[str]],
    grants: list[dict] | None = None,
) -> dict:
    tool_id = f"icon_tool_{uuid.uuid4().hex[:8]}"
    with owner.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": name,
                "content": TOOL_SOURCE,
                "meta": {
                    "description": "tool with uploaded icon",
                    "profile_image_url": f"/api/v1/files/{icon_file_id}/content",
                },
                "access_grants": grants or [],
            },
        )
    assert created.status_code == 200, created.text
    tracked["tools"].append(tool_id)
    return created.json()


def test_shared_tool_icon_loads_for_reader_while_private_icon_stays_blocked(
    page_for, admin, make_user, grant_tools_access, created_resources
):
    reader = make_user()
    outsider = make_user()
    grant_tools_access(reader)

    shared_name = f"Harbour Icon {uuid.uuid4().hex[:6]}"
    shared_tool, shared_icon_id = _create_tool_via_ui(
        page_for, admin, shared_name, BLUE, created_resources
    )
    with admin.client() as client:
        shared = client.post(
            f"/api/v1/tools/id/{shared_tool['id']}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
    assert shared.status_code == 200, shared.text

    private_icon_id = _upload_file(admin, "private-icon.png", _png(RED), "image/png")
    created_resources["files"].append(private_icon_id)
    _create_tool_via_api(
        admin, f"Private Icon {uuid.uuid4().hex[:6]}", private_icon_id, created_resources
    )

    shared_icon_url = f"/api/v1/files/{shared_icon_id}/content"
    icon_statuses: list[int] = []

    reader_page = page_for(reader)
    reader_page.on(
        "response",
        lambda response: (
            icon_statuses.append(response.status)
            if response.request.method == "GET" and response.url.endswith(shared_icon_url)
            else None
        ),
    )
    reader_page.goto("/workspace/tools")

    search = reader_page.get_by_placeholder("Search Tools")
    expect(search).to_be_visible()
    search.fill(shared_name)

    main = reader_page.get_by_role("main")
    expect(main.get_by_text(shared_name, exact=True)).to_be_visible()
    icon = main.locator(f"img[src$='{shared_icon_url}']")
    expect(icon).to_have_count(1)

    state = _wait_for_image_settle(icon, expect_colour=BLUE)
    for _ in range(20):
        if icon_statuses:
            break
        reader_page.wait_for_timeout(100)

    assert icon_statuses, f"browser never requested {shared_icon_url}"
    assert all(status == 200 for status in icon_statuses), (
        f"reader's Workspace > Tools request for {shared_icon_url} "
        f"returned {icon_statuses} (#36513)"
    )
    assert state["complete"] and state["naturalWidth"] > 0, (
        f"shared tool icon did not load cleanly for reader: {state} (#36513)"
    )
    assert _is_near(state["pixel"], BLUE), (
        f"shared tool icon rendered unexpected colour {state['pixel']}, expected {BLUE}"
    )

    private_icon_url = f"/api/v1/files/{private_icon_id}/content"
    for account in (outsider, reader):
        with account.client() as client:
            response = client.get(private_icon_url)
        assert response.status_code == 404, (
            f"unshared private tool icon returned {response.status_code} instead of 404"
        )


def test_regular_user_cannot_attach_inaccessible_or_non_image_file_as_tool_icon(
    page_for, admin, make_user, grant_tools_access, created_resources
):
    collaborator = make_user()
    grant_tools_access(collaborator)

    private_icon_id = _upload_file(admin, "admin-private.png", _png(RED), "image/png")
    created_resources["files"].append(private_icon_id)

    shared_icon_id = _upload_file(admin, "shared-icon.png", _png(BLUE), "image/png")
    created_resources["files"].append(shared_icon_id)
    shared_tool = _create_tool_via_api(
        admin,
        f"Collab Icon {uuid.uuid4().hex[:6]}",
        shared_icon_id,
        created_resources,
        grants=[
            grant("user", collaborator.id, "read"),
            grant("user", collaborator.id, "write"),
        ],
    )

    text_file_id = _upload_file(collaborator, "notes.txt", b"plain text", "text/plain")
    created_resources["files"].append(text_file_id)

    private_url = f"/api/v1/files/{private_icon_id}/content"
    text_url = f"/api/v1/files/{text_file_id}/content"
    original_url = f"/api/v1/files/{shared_icon_id}/content"

    with collaborator.client() as client:
        for label, bad_url, expected_status in (
            ("private file", private_url, 403),
            ("non-image file", text_url, 400),
        ):
            new_tool_id = f"bad_icon_{uuid.uuid4().hex[:8]}"
            created = client.post(
                "/api/v1/tools/create",
                json={
                    "id": new_tool_id,
                    "name": f"Bad {label} {new_tool_id}",
                    "content": TOOL_SOURCE,
                    "meta": {"description": "should fail", "profile_image_url": bad_url},
                },
            )
            if created.status_code == 200:
                created_resources["tools"].append(new_tool_id)
            assert created.status_code == expected_status, (
                f"creating a tool with {label} returned {created.status_code}, "
                f"expected {expected_status}: {created.text}"
            )

            updated = client.post(
                f"/api/v1/tools/id/{shared_tool['id']}/update",
                json={
                    "id": shared_tool["id"],
                    "name": shared_tool["name"],
                    "content": TOOL_SOURCE,
                    "meta": {"description": "tampered", "profile_image_url": bad_url},
                },
            )
            assert updated.status_code == expected_status, (
                f"updating a shared tool with {label} returned {updated.status_code}, "
                f"expected {expected_status}: {updated.text}"
            )

        still_blocked = client.get(private_url)
        assert still_blocked.status_code == 404, still_blocked.text

    # Collaborator can still open the shared tool, see its icon and save edits without changing it.
    editor_page = page_for(collaborator, path=f"/workspace/tools/edit?id={shared_tool['id']}")
    editor = editor_page.get_by_role("main")
    icon = editor.get_by_role("button", name="Upload", exact=True).locator("img")
    expect(icon).to_have_attribute("src", re.compile(rf"{re.escape(original_url)}$"))
    state = _wait_for_image_settle(icon, expect_colour=BLUE)
    assert state["complete"] and state["naturalWidth"] > 0 and _is_near(state["pixel"], BLUE), state

    editor.get_by_role("textbox", name="Tool Description").fill("updated by collaborator")
    editor.get_by_role("button", name="Save", exact=True).click()
    expect(editor_page.get_by_text("Tool updated successfully")).to_be_visible(
        timeout=SAVE_TIMEOUT_MS
    )

    with admin.client() as client:
        stored = client.get(f"/api/v1/tools/id/{shared_tool['id']}").json()
    assert stored["meta"]["description"] == "updated by collaborator"
    assert stored["meta"]["profile_image_url"] == original_url
