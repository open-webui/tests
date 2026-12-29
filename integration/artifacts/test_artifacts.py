"""Journey: library artifacts, the saved interactive pages people and models build and share.

Artifacts (Admin Settings > Features > Artifacts, `ENABLE_ARTIFACTS`) are off by default; switched
off, every artifact route answers 403, a previously issued view token returns 404, joining an
artifact's live room is refused and the model is offered no artifact tools, while saved artifacts
come back intact when switched on again. Creating and updating an artifact applies `put`, `edit`
and `delete` file operations all or none, stores PNG previews, records every page change as a
version in history, rejects stale `expected_version_id` edits with 409, restores earlier versions
without wiping saved state and deletes non-current versions while refusing to delete the live one.
`POST /{id}/view` issues a view token whose sandboxed URL serves `index.html` and `widget.html`
with the injected `window.openwebui` bridge and relative assets without carrying session auth,
locks down CSP and sandbox flags when tools are declared and rejects invalid tokens. Persistent
state updates broadcast live over the `artifact:{id}` Socket.IO room, and revoking a reader's
grant kicks them from the room so later state and page updates stop reaching them. Calling a tool
through `POST /{id}/call` runs declared tools the caller may access and refuses undeclared or
unauthorized tools. Since v0.14.1 (dev 5180e8140) such a tool always runs as the person using the
page and sees the real request, even when the page passes `__user__` or `__metadata__` itself.
The model's `search_artifacts` and `manage_artifact` tools respect direct and
folder-inherited access, open created pages beside the chat and attaching an artifact to a chat
with File Context injects its summary, page HTML and saved state only for people with read access.
The list filters by ownership, share status, permission and owner, sorts by title and dates with
matching totals and exposes only owners of artifacts the account may open.

Discriminates: passes on dev 5168c0b61 (8 of 8). In a backend copy, each of these turned its test
red: skipping `check_artifacts_enabled` (routes answered 200/400/404 with Artifacts off); skipping
the `expected_version_id` check on update (stale update answered 200 instead of 409); omitting the
`add_page_script` bridge injection (index.html lacked `window.openwebui`); skipping
`leave_room_for_users` on access update (revoked reader kept getting `artifact:state:updated` and
`artifact:updated`); bypassing the `artifact.data['tools']` allowlist in `call_artifact_tool`
(undeclared tool answered 200); dropping `has_artifact_access` on chat artifact attachments
(stranger's prompt received artifact HTML and saved state).

The test that a page's tool runs as the person using it passes on dev ee4b7d5e0 and fails on
13c37e7fc, the commit before 5180e8140. There the tool ran as the account the page named, and a
reader's page made its note for the page's owner. In a backend copy of ee4b7d5e0 that guarded only
`__user__`, the tool still saw the chat the page named and the test went red.

Since a3951a1258 (#37064, tightening 51ec2e377b / #36601) a preview is accepted only as a PNG
of at most 1 megapixel and 4 MiB. Other formats (JPEG, WebP, GIF, BMP, TIFF, ICO, PPM, PCX and
TGA) and oversized PNGs get 400 and leave the last preview in place. The test passes on dev
329d62a727 and fails on b4e68e0dce, the commit before (JPEG, 1001x1000 PNG and over-4 MiB PNG
previews are saved).

Since 18568e0a92 (#36742) the frame around a page picks its sandbox and the view answer no longer
names one, so the test reads the sandbox flags from the policy each served page carries. In a
backend copy of dev 20e2893512 it went red when a page without tools got the closed flags, and
when a page with tools got the open ones.

Since f5bdf826fa, `POST /{id}/call` refuses with 409 until the caller has approved the artifact's
current version in `ui.artifactTools`, and refuses a reader again after an edit changes the page
until they approve the new version. The tool-call test passes on dev cbfec02ec0 and fails on
f5bdf826fa~1 (unapproved calls answer 200 instead of 409).
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import time
import uuid
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from harness.artifacts import (
    ARTIFACTS,
    DEFAULT_HTML,
    create_artifact,
    put_op,
    switch_artifacts,
    tiny_png,
)
from harness.chat import ask
from harness.socket_client import SocketSession, connected
from harness.tool_calls import offered_tools, run_tool
from harness.upstream import conversation

Image = pytest.importorskip("PIL.Image")
PngImagePlugin = pytest.importorskip("PIL.PngImagePlugin")

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ARTIFACT_TOOLS = {"search_artifacts", "manage_artifact"}
ARTIFACT_SHARING = {"sharing": {"artifacts": True}}
FOLDER_SHARING = {"sharing": {"folders": True}}
EVERYONE_READS = grant("user", "*", "read")
# long enough for a leaked live event to arrive after revocation
QUIET_PERIOD = 1.5

PUBLIC_TOOL_SOURCE = '''class Tools:
    async def ping(self, msg: str) -> str:
        """Echo back a message."""
        return f"pong:{msg}"

    async def echo(self, val: str) -> str:
        """Secondary tool not allowlisted on the artifact."""
        return f"echo:{val}"
'''

PRIVATE_TOOL_SOURCE = '''class Tools:
    async def secret_op(self, x: str) -> str:
        """Restricted tool only granted to one user."""
        return f"secret:{x}"
'''

WHOAMI_TOOL_SOURCE = '''import json


class Tools:
    async def whoami(self, __user__: dict = None, __metadata__: dict = None) -> str:
        """Say which account and request the tool runs for."""
        return json.dumps({"user_id": (__user__ or {}).get("id"), "metadata": __metadata__})
'''


def _ok(response: httpx.Response):
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _page_sandbox(page: httpx.Response) -> set[str]:
    """The sandbox flags a served page's own policy gives it."""
    csp = page.headers.get("content-security-policy", "")
    for directive in csp.split(";"):
        name, _, flags = directive.strip().partition(" ")
        if name == "sandbox":
            return set(flags.split())
    raise AssertionError(f"the page is served without a sandbox in its policy: {csp!r}")


@pytest.fixture
def artifacts_on(admin, preserve):
    preserve("admin_config")
    switch_artifacts(admin, True, ENABLE_FOLDERS=True)


def _share(owner: Actor, artifact_id: str, *grants: dict) -> dict:
    with owner.client() as client:
        return _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/access/update", json={"access_grants": list(grants)}
            )
        )


def _approve_tools(actor: Actor, artifact_id: str, version_id: str) -> None:
    with actor.client() as client:
        current = _ok(client.get("/api/v1/users/user/settings")) or {}
        existing = (current.get("ui") or {}).get("artifactTools") or {}
        _ok(
            client.post(
                "/api/v1/users/user/settings/update",
                json={"ui": {"artifactTools": {**existing, artifact_id: version_id}}},
            )
        )


def _readers_and_writers(*, readers=(), writers=()) -> list[dict]:
    grants = [grant("user", account.id, "read") for account in (*readers, *writers)]
    return grants + [grant("user", account.id, "write") for account in writers]


def _get(actor: Actor, artifact_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(f"{ARTIFACTS}/{artifact_id}")


def _found(actor: Actor, query: str = "") -> list[str]:
    with actor.client() as client:
        listed = _ok(client.get(f"{ARTIFACTS}/search", params={"query": query} if query else {}))
    return [item["id"] for item in listed["items"]]


def _artifact_events(session: SocketSession, artifact_id: str) -> list[dict]:
    found = []
    for entry in list(session.events):
        event = entry.get("data") if isinstance(entry, dict) else None
        if not isinstance(event, dict):
            continue
        payload = event.get("data") or {}
        if payload.get("id") == artifact_id and str(event.get("type", "")).startswith("artifact:"):
            found.append({"type": event["type"], "data": payload})
    return found


def _wait_for_artifact_event(
    session: SocketSession, artifact_id: str, event_type: str, check=None, timeout: float = 10.0
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in _artifact_events(session, artifact_id):
            if event["type"] == event_type and (check is None or check(event["data"])):
                return event
        time.sleep(0.05)
    raise AssertionError(
        f"no {event_type} event arrived for artifact {artifact_id} within {timeout}s; "
        f"seen={_artifact_events(session, artifact_id)}"
    )


def _tab_opened(session: SocketSession, href: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for entry in list(session.events):
            event = entry.get("data") or {}
            if (
                event.get("type") == "chat:tab:open"
                and (event.get("data") or {}).get("href") == href
            ):
                return True
        time.sleep(0.05)
    return False


def _tool(actor: Actor, upstream, name: str, **arguments) -> dict | list | str:
    with actor.client() as client:
        raw = run_tool(client, upstream, name, arguments)
    try:
        return json.loads(raw)
    except ValueError:
        return raw


@contextlib.contextmanager
def _workspace_tool(admin: Actor, source: str, access_grants: list[dict]) -> Iterator[str]:
    tool_id = f"art_tool_{_tag()}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": f"Tool {tool_id}",
                "content": source,
                "meta": {"description": "artifact tool test"},
                "access_grants": access_grants,
            },
        )
    assert created.status_code == 200, f"creating tool {tool_id} failed: {created.text}"
    try:
        yield tool_id
    finally:
        with admin.client() as fresh:
            fresh.delete(f"/api/v1/tools/id/{tool_id}/delete")


def test_switching_artifacts_off_refuses_every_route_live_room_view_and_tools(
    admin, make_user, upstream, preserve
):
    preserve("admin_config")
    switch_artifacts(admin, True)
    owner = make_user()
    artifact = create_artifact(owner, f"Survives switch {_tag()}")
    version_id = artifact["version_id"]

    with owner.client() as client:
        assert _ok(client.get("/api/config"))["features"]["enable_artifacts"] is True
        offered = offered_tools(client, upstream)
        view = _ok(
            client.post(f"{ARTIFACTS}/{artifact['id']}/view", json={"origin": owner.base_url})
        )
    assert ARTIFACT_TOOLS <= offered, (
        f"with Artifacts on the model is not offered {ARTIFACT_TOOLS - offered}"
    )
    with httpx.Client(base_url=owner.base_url, timeout=15.0) as anon:
        assert anon.get(view["path"]).status_code == 200
    with connected(owner) as tab:
        assert tab.call("artifact:join", {"artifact_id": artifact["id"]}) is True

    switch_artifacts(admin, False)
    base = f"{ARTIFACTS}/{artifact['id']}"
    routes = [
        ("GET", f"{ARTIFACTS}/search", None),
        ("GET", f"{ARTIFACTS}/owners", None),
        ("POST", f"{ARTIFACTS}/create", {"title": "while off", "operations": []}),
        ("GET", base, None),
        ("POST", f"{base}/update", {"expected_version_id": version_id, "title": "off"}),
        ("POST", f"{base}/access/update", {"access_grants": []}),
        ("DELETE", f"{base}/delete", None),
        ("POST", f"{base}/view", {"origin": owner.base_url}),
        ("GET", f"{base}/state", None),
        ("POST", f"{base}/state/update", {"changes": {"x": 1}}),
        ("POST", f"{base}/call", {"name": "a.b", "arguments": {}}),
        ("GET", f"{base}/preview", None),
        ("GET", f"{base}/history", None),
        ("GET", f"{base}/history/{version_id}", None),
        ("DELETE", f"{base}/history/{version_id}", None),
        (
            "POST",
            f"{base}/update/version",
            {"version_id": version_id, "expected_version_id": version_id},
        ),
    ]
    for actor in (owner, admin):
        with actor.client() as client:
            assert _ok(client.get("/api/config"))["features"]["enable_artifacts"] is False, (
                "the app still advertises Artifacts after the admin switched it off"
            )
            answered = {
                f"{method} {path}": client.request(method, path, json=body).status_code
                for method, path, body in routes
            }
        open_routes = {route: code for route, code in answered.items() if code != 403}
        assert not open_routes, (
            f"with Artifacts off these routes still answer {actor.role}: {open_routes}"
        )

    with httpx.Client(base_url=owner.base_url, timeout=15.0) as anon:
        view_while_off = anon.get(view["path"])
    assert view_while_off.status_code == 404, (
        f"an existing view token still served the page with Artifacts off: "
        f"{view_while_off.status_code}"
    )
    with connected(owner) as tab:
        assert tab.call("artifact:join", {"artifact_id": artifact["id"]}) is False, (
            "a socket still joined an artifact room while Artifacts was off"
        )
    with owner.client() as client:
        offered_off = offered_tools(client, upstream)
    assert not ARTIFACT_TOOLS & offered_off, (
        f"with Artifacts off the model is still offered {ARTIFACT_TOOLS & offered_off}"
    )

    switch_artifacts(admin, True)
    kept = _ok(_get(owner, artifact["id"]))
    assert kept["title"] == artifact["title"], f"the artifact changed while off: {kept}"


def test_artifact_lifecycle_files_operations_preview_and_delete(make_user, artifacts_on):
    owner = make_user()
    tag = _tag()
    binary_payload = b"\x00\x01\x02artifact-bin"
    binary_b64 = base64.b64encode(binary_payload).decode("ascii")

    with owner.client() as client:
        no_index = client.post(
            f"{ARTIFACTS}/create",
            json={"title": f"Broken {tag}", "operations": [put_op("notes.txt", "no index")]},
        )
        blank_title = client.post(
            f"{ARTIFACTS}/create",
            json={"title": "   ", "operations": [put_op("index.html", DEFAULT_HTML)]},
        )
        traversal = client.post(
            f"{ARTIFACTS}/create",
            json={
                "title": f"Escape {tag}",
                "operations": [
                    put_op("index.html", DEFAULT_HTML),
                    put_op("../secret.txt", "nope"),
                ],
            },
        )
    for label, resp in (
        ("missing index.html", no_index),
        ("blank title", blank_title),
        ("path traversal", traversal),
    ):
        assert resp.status_code == 400, f"{label} was accepted: {resp.status_code} {resp.text}"
    assert _found(owner, tag) == [], "failed create attempts left artifacts behind"

    created = create_artifact(
        owner,
        f"Tracker {tag}",
        operations=[
            put_op(
                "index.html",
                f"<!doctype html><html><head><title>Tracker</title></head>"
                f"<body><h1>Version One {tag}</h1></body></html>",
            ),
            put_op("assets/app.js", "window.APP_READY = true;\n"),
            put_op("assets/style.css", "body { color: #111; }\n"),
            put_op("assets/blob.bin", binary_b64, encoding="base64"),
        ],
        commit_message="initial release",
    )
    artifact_id = created["id"]
    v1 = created["version_id"]
    assert v1, "creating an artifact did not assign an initial version_id"

    fetched = _ok(_get(owner, artifact_id))
    assert fetched["title"] == f"Tracker {tag}"
    assert fetched["write_access"] is True
    assert fetched["user"]["id"] == owner.id
    assert "state" not in fetched
    files_by_path = {entry["path"]: entry for entry in fetched["data"]["files"]}
    assert set(files_by_path) == {
        "index.html",
        "assets/app.js",
        "assets/style.css",
        "assets/blob.bin",
    }
    assert files_by_path["assets/app.js"]["content_type"] == "text/javascript"
    assert files_by_path["assets/blob.bin"]["size"] == len(binary_payload)
    assert all("storage_path" not in entry for entry in files_by_path.values()), (
        f"internal storage_path leaked in GET response: {files_by_path}"
    )

    with owner.client() as client:
        # All-or-none check: valid put followed by invalid edit must leave v1 intact
        half_failed = client.post(
            f"{ARTIFACTS}/{artifact_id}/update",
            json={
                "expected_version_id": v1,
                "operations": [
                    put_op("temp.txt", "should roll back"),
                    {"op": "edit", "path": "index.html", "old_text": "NOT_THERE", "new_text": "x"},
                ],
            },
        )
        delete_index = client.post(
            f"{ARTIFACTS}/{artifact_id}/update",
            json={
                "expected_version_id": v1,
                "operations": [{"op": "delete", "path": "index.html"}],
            },
        )
    assert half_failed.status_code == 400, f"half-failed edit accepted: {half_failed.text}"
    assert delete_index.status_code == 400, f"deleting index.html accepted: {delete_index.text}"
    after_failed = _ok(_get(owner, artifact_id))
    assert after_failed["version_id"] == v1
    assert "temp.txt" not in {f["path"] for f in after_failed["data"]["files"]}

    with owner.client() as client:
        updated = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update",
                json={
                    "expected_version_id": v1,
                    "title": f"Tracker Pro {tag}",
                    "commit_message": "rename and tweak files",
                    "operations": [
                        {
                            "op": "edit",
                            "path": "index.html",
                            "old_text": f"Version One {tag}",
                            "new_text": f"Version Two {tag}",
                        },
                        put_op("notes/info.txt", "extra file"),
                        {"op": "delete", "path": "assets/style.css"},
                    ],
                },
            )
        )
    v2 = updated["version_id"]
    assert v2 != v1
    assert updated["title"] == f"Tracker Pro {tag}"
    updated_paths = {entry["path"] for entry in updated["data"]["files"]}
    assert updated_paths == {"index.html", "assets/app.js", "assets/blob.bin", "notes/info.txt"}

    # Preview upload: rejects non-image, ignores stale version_id, saves and serves current PNG
    png_bytes = tiny_png()
    with owner.client() as client:
        assert client.get(f"{ARTIFACTS}/{artifact_id}/preview").status_code == 404
        bad_preview = client.post(
            f"{ARTIFACTS}/{artifact_id}/preview",
            data={"version_id": v2},
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad_preview.status_code == 400, bad_preview.text
        stale_preview = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/preview",
                data={"version_id": v1},
                files={"file": ("preview.png", png_bytes, "image/png")},
            )
        )
        assert stale_preview is False, "a preview for an outdated version should not overwrite live"
        saved_preview = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/preview",
                data={"version_id": v2},
                files={"file": ("preview.png", png_bytes, "image/png")},
            )
        )
        assert saved_preview is True
        served_preview = client.get(f"{ARTIFACTS}/{artifact_id}/preview")
        assert served_preview.status_code == 200
        assert served_preview.headers["content-type"] == "image/png"
        assert served_preview.content.startswith(b"\x89PNG\r\n\x1a\n")
        meta_after_preview = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["meta"]
        assert meta_after_preview["preview"] == {"version_id": v2}, (
            f"preview metadata exposed more than version_id: {meta_after_preview}"
        )

        deleted = _ok(client.delete(f"{ARTIFACTS}/{artifact_id}/delete"))
    assert deleted is True
    assert _get(owner, artifact_id).status_code == 404, "deleted artifact still opens"
    assert _found(owner, tag) == [], "deleted artifact still shows in search"


def test_version_history_restore_conflict_and_delete(make_user, artifacts_on):
    owner = make_user()
    tag = _tag()
    created = create_artifact(
        owner,
        f"Notes App v1 {tag}",
        operations=[put_op("index.html", f"<!doctype html><html><body>v1-{tag}</body></html>")],
        commit_message="v1 initial",
    )
    artifact_id = created["id"]
    v1 = created["version_id"]

    with owner.client() as client:
        v2_resp = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update",
                json={
                    "expected_version_id": v1,
                    "title": f"Notes App v2 {tag}",
                    "operations": [
                        put_op("index.html", f"<!doctype html><html><body>v2-{tag}</body></html>")
                    ],
                    "commit_message": "v2 middle",
                },
            )
        )
        v2 = v2_resp["version_id"]
        v3_resp = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update",
                json={
                    "expected_version_id": v2,
                    "title": f"Notes App v3 {tag}",
                    "operations": [
                        put_op("index.html", f"<!doctype html><html><body>v3-{tag}</body></html>")
                    ],
                    "commit_message": "v3 latest",
                },
            )
        )
        v3 = v3_resp["version_id"]

        history = _ok(client.get(f"{ARTIFACTS}/{artifact_id}/history"))
        assert [entry["id"] for entry in history] == [v3, v2, v1], (
            f"history is not newest-first: {history}"
        )
        assert [entry["commit_message"] for entry in history] == [
            "v3 latest",
            "v2 middle",
            "v1 initial",
        ]
        assert [entry["parent_id"] for entry in history] == [v2, v1, None]

        entry_v1 = _ok(client.get(f"{ARTIFACTS}/{artifact_id}/history/{v1}"))
        assert entry_v1["id"] == v1 and entry_v1["user"]["name"] == owner.name
        assert client.get(f"{ARTIFACTS}/{artifact_id}/history/missing-id").status_code == 404

        # Stale expected_version_id must be rejected on both update and version restore
        stale_update = client.post(
            f"{ARTIFACTS}/{artifact_id}/update",
            json={"expected_version_id": v1, "title": "Stale overwrite"},
        )
        assert stale_update.status_code == 409, (
            f"stale update not rejected with 409: {stale_update.status_code} {stale_update.text}"
        )
        detail = stale_update.json()["detail"]
        assert detail["code"] == "version_conflict" and detail["current_version_id"] == v3

        stale_restore = client.post(
            f"{ARTIFACTS}/{artifact_id}/update/version",
            json={"version_id": v1, "expected_version_id": v1},
        )
        assert stale_restore.status_code == 409, (
            f"stale restore was not rejected with 409: {stale_restore.status_code}"
        )

        # Save persistent state before restoring v1: state must survive version restore
        _ok(
            client.post(f"{ARTIFACTS}/{artifact_id}/state/update", json={"changes": {"saved": tag}})
        )
        restored = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update/version",
                json={"version_id": v1, "expected_version_id": v3},
            )
        )
        assert restored["version_id"] == v1
        assert restored["title"] == f"Notes App v1 {tag}"
        assert _ok(client.get(f"{ARTIFACTS}/{artifact_id}/state")) == {"saved": tag}, (
            "restoring an earlier version wiped the artifact's saved state"
        )
        view_restored = _ok(
            client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": owner.base_url})
        )
    with httpx.Client(base_url=owner.base_url, timeout=15.0) as anon:
        served = anon.get(view_restored["path"])
    assert served.status_code == 200 and f"v1-{tag}" in served.text, (
        "the restored version did not become what the view endpoint serves"
    )

    with owner.client() as client:
        # Deleting the live version is refused; deleting an inactive middle version reparents v3->v1
        delete_current = client.delete(f"{ARTIFACTS}/{artifact_id}/history/{v1}")
        assert delete_current.status_code == 400, (
            f"deleting the current version was accepted: {delete_current.status_code}"
        )
        assert _ok(client.delete(f"{ARTIFACTS}/{artifact_id}/history/{v2}")) is True
        assert client.delete(f"{ARTIFACTS}/{artifact_id}/history/{v2}").status_code == 404
        remaining = _ok(client.get(f"{ARTIFACTS}/{artifact_id}/history"))
        assert [entry["id"] for entry in remaining] == [v3, v1]
        v3_after = next(entry for entry in remaining if entry["id"] == v3)
        assert v3_after["parent_id"] == v1, (
            f"deleting middle version did not reparent child to v1: {v3_after}"
        )


def test_view_token_serves_sandboxed_html_assets_widget_and_rejects_invalid_tokens(
    admin, make_user, artifacts_on
):
    owner = make_user()
    tag = _tag()
    raw_bytes = b"\x89DATA\x00\xff"
    artifact = create_artifact(
        owner,
        f"Widget Demo {tag}",
        operations=[
            put_op(
                "index.html",
                f"<!doctype html><html><head><title>v1</title></head>"
                f"<body><main>Page v1 {tag}</main></body></html>",
            ),
            put_op(
                "widget.html",
                f"<!doctype html><html><head></head><body><section>Tile {tag}</section>"
                "</body></html>",
            ),
            put_op("assets/app.js", f"console.log('asset-{tag}');\n"),
            put_op(
                "assets/data.bin",
                base64.b64encode(raw_bytes).decode("ascii"),
                encoding="base64",
            ),
        ],
    )
    artifact_id = artifact["id"]
    v1 = artifact["version_id"]

    with owner.client() as client:
        _ok(client.post(f"{ARTIFACTS}/{artifact_id}/state/update", json={"changes": {"n": 42}}))
        updated = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update",
                json={
                    "expected_version_id": v1,
                    "operations": [
                        {
                            "op": "edit",
                            "path": "index.html",
                            "old_text": f"Page v1 {tag}",
                            "new_text": f"Page v2 {tag}",
                        }
                    ],
                },
            )
        )
        v2 = updated["version_id"]

        for bad_origin in ("javascript:alert(1)", "not-a-url", "https://example.com/path"):
            bad = client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": bad_origin})
            assert bad.status_code == 400, f"invalid origin {bad_origin!r} accepted: {bad.text}"

        view_live = _ok(
            client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": owner.base_url})
        )
        view_v1 = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/view",
                json={"origin": owner.base_url, "version_id": v1},
            )
        )

    assert view_live["path"].startswith(f"{ARTIFACTS}/view/") and view_live["path"].endswith("/")
    assert view_live["closed"] is False
    assert view_live["state"] == {"n": 42}

    # Sandboxed iframe has null origin and sends no Authorization header or cookies
    with httpx.Client(base_url=owner.base_url, timeout=15.0) as anon:
        index_resp = anon.get(view_live["path"])
        assert index_resp.status_code == 200
        assert index_resp.headers["content-type"].startswith("text/html")
        assert f"Page v2 {tag}" in index_resp.text
        assert "window.openwebui" in index_resp.text, (
            "index.html is missing window.openwebui bridge"
        )
        assert index_resp.text.lower().startswith("<!doctype html>"), (
            "bridge script was injected before the doctype"
        )
        open_sandbox = _page_sandbox(index_resp)
        assert {"allow-scripts", "allow-downloads", "allow-popups"} <= open_sandbox, (
            f"a page without tools cannot run scripts, download or open popups: {open_sandbox}"
        )
        assert "allow-same-origin" not in open_sandbox, (
            f"a page without tools runs with an origin of its own: {open_sandbox}"
        )
        assert index_resp.headers["x-content-type-options"] == "nosniff"
        assert index_resp.headers["referrer-policy"] == "no-referrer"
        assert index_resp.headers["cache-control"] == "private, no-store"

        js_resp = anon.get(f"{view_live['path']}assets/app.js")
        assert js_resp.status_code == 200
        assert js_resp.headers["content-type"].startswith("text/javascript")
        assert js_resp.text == f"console.log('asset-{tag}');\n"
        assert "window.openwebui" not in js_resp.text

        widget_resp = anon.get(f"{view_live['path']}widget.html")
        assert widget_resp.status_code == 200
        assert widget_resp.headers["content-type"].startswith("text/html")
        assert f"Tile {tag}" in widget_resp.text
        assert "window.openwebui" in widget_resp.text

        bin_resp = anon.get(f"{view_live['path']}assets/data.bin")
        assert bin_resp.status_code == 200 and bin_resp.content == raw_bytes

        assert anon.get(f"{view_live['path']}does-not-exist.txt").status_code == 404

        v1_resp = anon.get(view_v1["path"])
        assert v1_resp.status_code == 200 and f"Page v1 {tag}" in v1_resp.text

        bad_token = anon.get(f"{ARTIFACTS}/view/invalid.token.value/")
        assert bad_token.status_code == 401, (
            f"an invalid view token was not rejected with 401: {bad_token.status_code}"
        )
        session_jwt_as_view = anon.get(f"{ARTIFACTS}/view/{owner.token}/")
        assert session_jwt_as_view.status_code == 401, (
            f"a regular login JWT worked as an artifact view token: "
            f"{session_jwt_as_view.status_code}"
        )

    # Declaring a tool switches the page to closed sandbox + locked-down CSP
    with _workspace_tool(admin, PUBLIC_TOOL_SOURCE, [EVERYONE_READS]) as tool_id:
        with owner.client() as client:
            _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/update",
                    json={"expected_version_id": v2, "tools": [f"{tool_id}.ping"]},
                )
            )
            closed_view = _ok(
                client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": owner.base_url})
            )
        assert closed_view["closed"] is True
        assert [t["name"] for t in closed_view["tools"]] == [f"{tool_id}.ping"]
        with httpx.Client(base_url=owner.base_url, timeout=15.0) as anon:
            closed_page = anon.get(closed_view["path"])
        csp = closed_page.headers["content-security-policy"]
        directives = {part.strip() for part in csp.split(";")}
        assert closed_page.status_code == 200
        closed_sandbox = _page_sandbox(closed_page)
        assert "allow-scripts" in closed_sandbox, (
            f"a page with tools cannot run its scripts: {closed_sandbox}"
        )
        assert not {"allow-downloads", "allow-popups", "allow-same-origin"} & closed_sandbox, (
            f"a page with tools can still download, open popups or use an origin: {closed_sandbox}"
        )
        assert "default-src 'none'" in directives, (
            f"closed page CSP did not lock down default-src: {csp}"
        )
        # Shared /view/ prefix keeps the CSP path under Firefox's 513-char limit (#36460)
        assert f"connect-src data: blob: {owner.base_url}{ARTIFACTS}/view/" in directives, (
            f"closed page CSP did not scope connect-src to the shared artifact view prefix: {csp}"
        )


def test_persistent_state_live_socketio_sync_and_revoked_reader_kick(
    admin, make_user, artifacts_on
):
    owner, removed, kept, writer, stranger = (
        make_user(),
        make_user(),
        make_user(),
        make_user(),
        make_user(),
    )
    make_group(admin, [owner], ARTIFACT_SHARING)
    tag = _tag()
    artifact = create_artifact(owner, f"Shared Counter {tag}")
    artifact_id = artifact["id"]
    v1 = artifact["version_id"]
    _share(owner, artifact_id, *_readers_and_writers(readers=[removed, kept], writers=[writer]))

    with removed.client() as client:
        removed_view = _ok(
            client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": removed.base_url})
        )
    with httpx.Client(base_url=removed.base_url, timeout=15.0) as anon:
        assert anon.get(removed_view["path"]).status_code == 200

    with (
        connected(owner) as owner_tab,
        connected(removed) as removed_tab,
        connected(kept) as kept_tab,
        connected(stranger) as stranger_tab,
    ):
        assert owner_tab.call("artifact:join", {"artifact_id": artifact_id}) is True
        assert removed_tab.call("artifact:join", {"artifact_id": artifact_id}) is True
        assert kept_tab.call("artifact:join", {"artifact_id": artifact_id}) is True
        assert stranger_tab.call("artifact:join", {"artifact_id": artifact_id}) is False, (
            "a stranger joined an artifact's live room"
        )

        with owner.client() as client:
            assert _ok(client.get(f"{ARTIFACTS}/{artifact_id}/state")) == {}
            _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/state/update",
                    json={"changes": {"count": 1, "temp": "drop-me"}, "client_id": "tab-owner"},
                )
            )
            # State updates are not page edits and must not bump version_id
            assert _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["version_id"] == v1

        for tab in (removed_tab, kept_tab):
            ev = _wait_for_artifact_event(
                tab,
                artifact_id,
                "artifact:state:updated",
                check=lambda data: data.get("changes", {}).get("count") == 1,
            )
            assert ev["data"]["client_id"] == "tab-owner"

        # Writer can update state and null removes keys
        with writer.client() as client:
            _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/state/update",
                    json={"changes": {"count": 2, "temp": None}, "client_id": "tab-writer"},
                )
            )
        _wait_for_artifact_event(
            kept_tab,
            artifact_id,
            "artifact:state:updated",
            check=lambda data: data.get("changes", {}).get("count") == 2,
        )
        with owner.client() as client:
            assert _ok(client.get(f"{ARTIFACTS}/{artifact_id}/state")) == {"count": 2}

        # Revoke `removed`, keeping `kept` and `writer`
        _share(owner, artifact_id, *_readers_and_writers(readers=[kept], writers=[writer]))
        _wait_for_artifact_event(kept_tab, artifact_id, "artifact:access:updated")
        events_before_post_revoke = len(_artifact_events(removed_tab, artifact_id))

        with owner.client() as client:
            _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/state/update",
                    json={"changes": {"secret": f"after-{tag}"}},
                )
            )
            v2_resp = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/update",
                    json={"expected_version_id": v1, "title": f"Private Now {tag}"},
                )
            )

        _wait_for_artifact_event(
            kept_tab,
            artifact_id,
            "artifact:state:updated",
            check=lambda data: data.get("changes", {}).get("secret") == f"after-{tag}",
        )
        _wait_for_artifact_event(
            kept_tab,
            artifact_id,
            "artifact:updated",
            check=lambda data: data.get("version_id") == v2_resp["version_id"],
        )
        # wait long enough for leaked updates to arrive had the revoked reader stayed in the room
        time.sleep(QUIET_PERIOD)
        leaked_to_removed = _artifact_events(removed_tab, artifact_id)[events_before_post_revoke:]
        assert not any(
            ev["type"] in ("artifact:state:updated", "artifact:updated") for ev in leaked_to_removed
        ), f"revoked reader still received live updates after revoke: {leaked_to_removed}"
        assert _artifact_events(stranger_tab, artifact_id) == [], (
            "a stranger received live artifact events"
        )

        # Delete broadcasts artifact:deleted to remaining viewers
        with owner.client() as client:
            _ok(client.delete(f"{ARTIFACTS}/{artifact_id}/delete"))
        _wait_for_artifact_event(kept_tab, artifact_id, "artifact:deleted")

    assert _get(removed, artifact_id).status_code in (403, 404)
    with httpx.Client(base_url=removed.base_url, timeout=15.0) as anon:
        assert anon.get(removed_view["path"]).status_code == 404, (
            "a revoked reader's earlier view token still worked"
        )


def test_artifact_tool_call_enforces_allowlist_and_caller_tool_access(
    admin, make_user, artifacts_on
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    make_group(admin, [owner], ARTIFACT_SHARING)

    with (
        _workspace_tool(admin, PUBLIC_TOOL_SOURCE, [EVERYONE_READS]) as public_tool,
        _workspace_tool(admin, PRIVATE_TOOL_SOURCE, [grant("user", owner.id, "read")]) as priv_tool,
        _workspace_tool(admin, PRIVATE_TOOL_SOURCE, []) as admin_only_tool,
    ):
        # Owner cannot declare a tool they have no access to or a machine.* tool
        with owner.client() as client:
            unauth_declare = client.post(
                f"{ARTIFACTS}/create",
                json={
                    "title": "Bad tools",
                    "operations": [put_op("index.html", DEFAULT_HTML)],
                    "tools": [f"{admin_only_tool}.secret_op"],
                },
            )
            machine_declare = client.post(
                f"{ARTIFACTS}/create",
                json={
                    "title": "Machine tool",
                    "operations": [put_op("index.html", DEFAULT_HTML)],
                    "tools": ["machine.run_command"],
                },
            )
        assert unauth_declare.status_code == 400, (
            f"owner declared a tool they cannot use: {unauth_declare.status_code} "
            f"{unauth_declare.text}"
        )
        assert machine_declare.status_code == 400, (
            f"machine.* tool was allowed on an artifact: {machine_declare.status_code}"
        )

        artifact = create_artifact(
            owner,
            f"Tool App {_tag()}",
            tools=[f"{public_tool}.ping", f"{priv_tool}.secret_op"],
        )
        artifact_id = artifact["id"]
        v1 = artifact["version_id"]
        _share(owner, artifact_id, grant("user", reader.id, "read"))

        # Calls are refused with 409 until the viewer approves this artifact version
        for actor in (owner, reader):
            with actor.client() as client:
                unapproved = client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{public_tool}.ping", "arguments": {"msg": "early"}},
                )
            assert unapproved.status_code == 409, (
                f"unapproved tool call was not refused with 409: "
                f"{unapproved.status_code} {unapproved.text}"
            )

        _approve_tools(owner, artifact_id, v1)
        _approve_tools(reader, artifact_id, v1)

        with owner.client() as client:
            ping_owner = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{public_tool}.ping", "arguments": {"msg": "hi"}},
                )
            )
            secret_owner = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{priv_tool}.secret_op", "arguments": {"x": "ok"}},
                )
            )
            undeclared = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{public_tool}.echo", "arguments": {"val": "nope"}},
            )
        assert ping_owner == {"result": "pong:hi"}
        assert secret_owner == {"result": "secret:ok"}
        assert undeclared.status_code == 403, (
            f"undeclared tool call was not refused with 403: {undeclared.status_code}"
        )

        with reader.client() as client:
            ping_reader = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{public_tool}.ping", "arguments": {"msg": "reader"}},
                )
            )
            unauth_call = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{priv_tool}.secret_op", "arguments": {"x": "steal"}},
            )
        assert ping_reader == {"result": "pong:reader"}
        assert unauth_call.status_code in (400, 403), (
            f"reader ran a declared tool they do not have access to: "
            f"{unauth_call.status_code} {unauth_call.text}"
        )
        assert "secret:steal" not in unauth_call.text

        # Editing the page invalidates the reader's approval until they approve the new version
        with owner.client() as client:
            updated = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/update",
                    json={
                        "expected_version_id": v1,
                        "operations": [
                            put_op("index.html", "<!doctype html><html><body>v2</body></html>")
                        ],
                    },
                )
            )
            v2 = updated["version_id"]
            assert _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{public_tool}.ping", "arguments": {"msg": "own-edit"}},
                )
            ) == {"result": "pong:own-edit"}
        with reader.client() as client:
            stale_reader = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{public_tool}.ping", "arguments": {"msg": "stale"}},
            )
        assert stale_reader.status_code == 409, (
            f"reader's old approval still worked after the page changed: "
            f"{stale_reader.status_code} {stale_reader.text}"
        )
        _approve_tools(reader, artifact_id, v2)
        with reader.client() as client:
            reapproved_reader = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/call",
                    json={"name": f"{public_tool}.ping", "arguments": {"msg": "reapproved"}},
                )
            )
        assert reapproved_reader == {"result": "pong:reapproved"}

        with stranger.client() as client:
            stranger_call = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{public_tool}.ping", "arguments": {"msg": "no"}},
            )
        assert stranger_call.status_code == 403


def _call(actor: Actor, artifact_id: str, name: str, arguments: dict):
    with actor.client() as client:
        called = client.post(
            f"{ARTIFACTS}/{artifact_id}/call", json={"name": name, "arguments": arguments}
        )
    return _ok(called)["result"]


def test_a_tool_called_from_an_artifact_runs_as_the_person_using_the_page(
    admin, make_user, artifacts_on
):
    owner, reader = make_user(), make_user()
    make_group(admin, [owner], ARTIFACT_SHARING)
    title = f"Shopping list {_tag()}"
    other_chat = {"chat_id": str(uuid.uuid4())}

    with _workspace_tool(admin, WHOAMI_TOOL_SOURCE, [EVERYONE_READS]) as tool_id:
        whoami = f"{tool_id}.whoami"
        artifact = create_artifact(
            owner, f"Who am I {_tag()}", tools=[whoami, "builtin.manage_note"]
        )
        artifact_id = artifact["id"]
        _share(owner, artifact_id, grant("user", reader.id, "read"))
        _approve_tools(owner, artifact_id, artifact["version_id"])
        _approve_tools(reader, artifact_id, artifact["version_id"])

        honest = _call(owner, artifact_id, whoami, {})
        owner_naming_reader = _call(
            owner, artifact_id, whoami, {"__user__": {"id": reader.id}, "__metadata__": other_chat}
        )
        reader_naming_owner = _call(reader, artifact_id, whoami, {"__user__": {"id": owner.id}})
        note = _call(
            reader,
            artifact_id,
            "builtin.manage_note",
            {
                "method": "create",
                "title": title,
                "content": "Milk, eggs, bread.",
                "__user__": {"id": owner.id},
            },
        )

    assert honest["user_id"] == owner.id, f"the tool ran for {honest['user_id']}, not the owner"
    assert owner_naming_reader["user_id"] == owner.id, (
        f"the page made its tool run as the account it named: {owner_naming_reader['user_id']}"
    )
    assert owner_naming_reader["metadata"] == honest["metadata"], (
        f"the page set what the tool knows about its request: {owner_naming_reader['metadata']}"
    )
    assert reader_naming_owner["user_id"] == reader.id, (
        f"a reader of the shared page ran its tool as {reader_naming_owner['user_id']}"
    )

    assert note.get("status") == "success", f"the page could not make a note: {note}"
    with reader.client() as client:
        reader_titles = [item["title"] for item in _ok(client.get("/api/v1/notes/"))]
    with owner.client() as client:
        owner_titles = [item["title"] for item in _ok(client.get("/api/v1/notes/"))]
        opened_by_owner = client.get(f"/api/v1/notes/{note['id']}")
    assert reader_titles.count(title) == 1, (
        f"the note is not in the reader's notes: {reader_titles}"
    )
    assert title not in owner_titles, "the note was made for the account the page named"
    assert opened_by_owner.status_code in (401, 403, 404), (
        f"the account the page named can open the note: {opened_by_owner.status_code}"
    )


def _folder(owner: Actor, name: str) -> str:
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json={"name": name}))["id"]


def test_model_builtin_artifact_tools_and_chat_attachment_respect_access(
    admin, make_user, upstream, artifacts_on, file_context_on
):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], {"sharing": {"artifacts": True, "folders": True}})
    tag = _tag()
    html_marker = f"MARKER_HTML_{tag}"
    state_marker = f"MARKER_STATE_{tag}"

    with connected(owner) as tab:
        created = _tool(
            owner,
            upstream,
            "manage_artifact",
            method="create",
            title=f"Budget {tag}",
            operations=[
                put_op(
                    "index.html",
                    f"<!doctype html><html><body><p>{html_marker}</p></body></html>",
                ),
                put_op("notes.txt", f"plain-note-{tag}"),
            ],
            state={"code": state_marker},
            commit_message="created by model",
        )
        assert created.get("status") == "success", f"model could not create artifact: {created}"
        artifact_id = created["id"]
        assert _tab_opened(tab, f"/artifacts/{artifact_id}"), (
            "the artifact the model created did not open beside the chat"
        )

    viewed = _tool(owner, upstream, "manage_artifact", method="view", id=artifact_id)
    assert viewed["title"] == f"Budget {tag}"
    assert viewed["state"] == {"code": state_marker}
    raw_file = _tool(
        owner, upstream, "manage_artifact", method="view", id=artifact_id, path="notes.txt"
    )
    assert raw_file == f"plain-note-{tag}", f"viewing file path returned: {raw_file!r}"

    # Broken update fails cleanly without mutating the artifact
    broken = _tool(
        owner,
        upstream,
        "manage_artifact",
        method="update",
        id=artifact_id,
        operations=[{"op": "delete", "path": "index.html"}],
    )
    assert "error" in broken, f"broken model update was accepted: {broken}"

    # Share directly with reader and writer, plus a second artifact inside a shared folder
    _share(owner, artifact_id, *_readers_and_writers(readers=[reader], writers=[writer]))
    folder_id = _folder(owner, f"SharedFolder {tag}")
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={"access_grants": [grant("user", reader.id, "read")]},
            )
        )
    folder_artifact = create_artifact(owner, f"FolderApp {tag}", folder_id=folder_id)

    reader_search = _tool(reader, upstream, "search_artifacts", query=tag)
    assert {entry["id"] for entry in reader_search} == {artifact_id, folder_artifact["id"]}, (
        f"search_artifacts for reader did not include direct and folder-shared items: "
        f"{reader_search}"
    )
    assert _tool(stranger, upstream, "search_artifacts", query=tag) == [], (
        "search_artifacts exposed private artifacts to a stranger"
    )

    assert (
        _tool(reader, upstream, "manage_artifact", method="view", id=folder_artifact["id"])["id"]
        == folder_artifact["id"]
    )
    stranger_view = _tool(stranger, upstream, "manage_artifact", method="view", id=artifact_id)
    assert "error" in stranger_view and html_marker not in json.dumps(stranger_view)

    reader_edit = _tool(
        reader, upstream, "manage_artifact", method="update", id=artifact_id, title="Hijacked"
    )
    assert "error" in reader_edit, f"reader edited artifact through model tool: {reader_edit}"

    writer_edit = _tool(
        writer,
        upstream,
        "manage_artifact",
        method="update",
        id=artifact_id,
        title=f"Budget v2 {tag}",
        open=False,
    )
    assert writer_edit.get("status") == "success", f"writer edit failed: {writer_edit}"
    assert _ok(_get(owner, artifact_id))["title"] == f"Budget v2 {tag}"

    writer_delete = _tool(writer, upstream, "manage_artifact", method="delete", id=artifact_id)
    assert "error" in writer_delete, f"writer deleted owner's artifact via tool: {writer_delete}"
    assert _get(owner, artifact_id).status_code == 200

    # Attaching the artifact to a chat injects its summary, HTML and state for authorized readers
    attachment = {"type": "artifact", "id": artifact_id, "name": f"Budget v2 {tag}"}
    for actor, should_see in ((reader, True), (stranger, False)):
        question = f"summarise this artifact {_tag()}"
        answering = reply.answering(question)
        upstream.queue(reply.text("ok", match=answering))
        with actor.client() as client:
            ask(client, question, chat_files=[attachment])
        requests = [req for req in upstream.chat_requests() if answering(req)]
        assert requests, f"provider never received prompt for {actor.role}"
        prompt_dump = json.dumps(conversation(requests[0]))
        if should_see:
            assert html_marker in prompt_dump, (
                f"attached artifact HTML was not injected into the prompt: {prompt_dump}"
            )
            assert state_marker in prompt_dump, (
                f"attached artifact saved state was not injected into the prompt: {prompt_dump}"
            )
        else:
            assert html_marker not in prompt_dump and state_marker not in prompt_dump, (
                f"stranger's chat attachment leaked artifact content: {prompt_dump}"
            )

    deleted = _tool(owner, upstream, "manage_artifact", method="delete", id=artifact_id)
    assert deleted.get("status") == "success", f"owner delete via model failed: {deleted}"
    assert _get(owner, artifact_id).status_code == 404


def _listing(actor: Actor, **params) -> tuple[list[str], int]:
    with actor.client() as client:
        listed = _ok(client.get(f"{ARTIFACTS}/search", params=params))
    return [item["title"] for item in listed["items"]], listed["total"]


def _owners(actor: Actor) -> list[str]:
    with actor.client() as client:
        return [owner["id"] for owner in _ok(client.get(f"{ARTIFACTS}/owners"))]


def test_artifact_list_filters_sorts_counts_and_owners(admin, make_user, artifacts_on):
    me, reading_from, writing_with, unrelated = (
        make_user(),
        make_user(),
        make_user(),
        make_user(),
    )
    make_group(admin, [reading_from, writing_with], ARTIFACT_SHARING)
    tag = _tag()
    title = {name: f"{name} {tag}" for name in ("Charlie", "Alpha", "Delta", "Bravo", "Echo")}

    charlie = create_artifact(me, title["Charlie"])
    create_artifact(me, title["Alpha"])
    delta = create_artifact(writing_with, title["Delta"])
    _share(writing_with, delta["id"], *_readers_and_writers(writers=[me]))
    bravo = create_artifact(reading_from, title["Bravo"])
    _share(reading_from, bravo["id"], *_readers_and_writers(readers=[me]))
    create_artifact(unrelated, title["Echo"])

    title["Charlie"] = f"Charlie v2 {tag}"
    with me.client() as client:
        _ok(
            client.post(
                f"{ARTIFACTS}/{charlie['id']}/update",
                json={"expected_version_id": charlie["version_id"], "title": title["Charlie"]},
            )
        )

    def shown(*names: str) -> tuple[list[str], int]:
        return [title[name] for name in names], len(names)

    expected = {
        "newest change first": ({}, shown("Charlie", "Bravo", "Delta", "Alpha")),
        "oldest change first": ({"direction": "asc"}, shown("Alpha", "Delta", "Bravo", "Charlie")),
        "by title": (
            {"order_by": "name", "direction": "asc"},
            shown("Alpha", "Bravo", "Charlie", "Delta"),
        ),
        "by title, reversed": (
            {"order_by": "name", "direction": "desc"},
            shown("Delta", "Charlie", "Bravo", "Alpha"),
        ),
        "oldest created first": (
            {"order_by": "created_at", "direction": "asc"},
            shown("Charlie", "Alpha", "Delta", "Bravo"),
        ),
        "created by you": ({"view_option": "created"}, shown("Charlie", "Alpha")),
        "shared with you": ({"view_option": "shared"}, shown("Bravo", "Delta")),
        "with write access": ({"permission": "write"}, shown("Charlie", "Delta", "Alpha")),
        "read only": ({"permission": "read_only"}, shown("Bravo")),
        "shared with you, write access": (
            {"view_option": "shared", "permission": "write"},
            shown("Delta"),
        ),
        "one owner": ({"owner_ids": [reading_from.id]}, shown("Bravo")),
        "two owners": ({"owner_ids": [reading_from.id, writing_with.id]}, shown("Bravo", "Delta")),
        "an owner whose artifacts you may not open": ({"owner_ids": [unrelated.id]}, shown()),
    }
    answered = {case: _listing(me, query=tag, **params) for case, (params, _) in expected.items()}
    wrong = {case: answered[case] for case, (_, want) in expected.items() if answered[case] != want}
    assert not wrong, f"the artifact list shows (titles, total): {wrong}"

    owners = _owners(me)
    assert owners[0] == me.id and set(owners[1:]) == {reading_from.id, writing_with.id}, (
        f"the owner filter offers {owners}: account first, then whoever shared an artifact with it"
    )
    assert _owners(unrelated) == [unrelated.id], (
        "the owner filter offers owners of artifacts the account may not open"
    )

    with me.client() as client:
        too_many = client.get(
            f"{ARTIFACTS}/search", params={"owner_ids": [f"user-{n}" for n in range(51)]}
        )
        most = client.get(
            f"{ARTIFACTS}/search", params={"owner_ids": [f"user-{n}" for n in range(50)]}
        )
    assert too_many.status_code == 422, f"51 owners accepted: {too_many.status_code}"
    assert most.status_code == 200, f"50 owners refused: {most.text}"


PREVIEW_COLOR = (24, 120, 200)
PREVIEW_MAX_BYTES = 4 * 1024 * 1024
NON_PNG_FORMATS = ["JPEG", "WEBP", "GIF", "BMP", "TIFF", "ICO", "PPM", "PCX", "TGA"]


def _picture_in(
    image_format: str, size: tuple[int, int] = (16, 16), *, pad_bytes: int = 0
) -> bytes:
    buffer = io.BytesIO()
    kwargs = {}
    if pad_bytes:
        info = PngImagePlugin.PngInfo()
        info.add_text("pad", "a" * pad_bytes)
        kwargs["pnginfo"] = info
    Image.new("RGB", size, color=PREVIEW_COLOR).save(buffer, format=image_format, **kwargs)
    return buffer.getvalue()


def _upload_preview(
    client: httpx.Client,
    artifact_id: str,
    version_id: str,
    payload: bytes,
    filename: str = "preview.png",
    content_type: str = "image/png",
):
    return client.post(
        f"{ARTIFACTS}/{artifact_id}/preview",
        data={"version_id": version_id},
        files={"file": (filename, payload, content_type)},
    )


def test_a_preview_must_be_a_png_within_size_limits(make_user, artifacts_on):
    """a3951a1258 (#37064): previews are restricted to PNG up to 1 megapixel and 4 MiB."""
    owner = make_user()
    artifact = create_artifact(owner, f"Tide chart {_tag()}")
    artifact_id, version_id = artifact["id"], artifact["version_id"]

    with owner.client() as client:
        for label, size in (("16x16", (16, 16)), ("1000x1000", (1000, 1000))):
            saved = _upload_preview(client, artifact_id, version_id, _picture_in("PNG", size))
            assert saved.status_code == 200 and saved.json() is True, (
                f"a {label} PNG preview was refused: {saved.status_code} {saved.text}"
            )
            served = client.get(f"{ARTIFACTS}/{artifact_id}/preview")
            assert served.status_code == 200, served.text
            assert served.headers["content-type"] == "image/png"
            with Image.open(io.BytesIO(served.content)) as shown:
                assert shown.format == "PNG", f"a {label} PNG preview is served as {shown.format}"
                assert shown.size == size, f"a {label} PNG preview came back as {shown.size}"
                pixel = shown.convert("RGB").getpixel((8, 8))
            assert pixel == PREVIEW_COLOR, (
                f"the {label} PNG preview is served with the colour {pixel}, "
                f"not the {PREVIEW_COLOR} uploaded"
            )
        kept = served.content

        refused_cases = [
            (
                image_format,
                _picture_in(image_format),
                f"preview.{image_format.lower()}",
                "image/*",
            )
            for image_format in NON_PNG_FORMATS
        ] + [
            ("1001x1000 PNG", _picture_in("PNG", (1001, 1000)), "large.png", "image/png"),
            (
                "PNG over 4 MiB",
                _picture_in("PNG", pad_bytes=PREVIEW_MAX_BYTES),
                "huge.png",
                "image/png",
            ),
        ]
        for label, payload, filename, content_type in refused_cases:
            refused = _upload_preview(
                client, artifact_id, version_id, payload, filename, content_type
            )
            assert refused.status_code == 400, (
                f"a {label} preview was accepted: {refused.status_code} {refused.text}"
            )
            assert refused.json()["detail"] == "Not an image", (
                f"a {label} preview returned unexpected detail: {refused.text}"
            )
        served = client.get(f"{ARTIFACTS}/{artifact_id}/preview")
    assert served.status_code == 200 and served.content == kept, (
        "a refused preview replaced the last good one"
    )
