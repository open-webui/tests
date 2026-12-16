"""Artifacts over the API: enabling the feature, creating pages, state and sharing helpers.

Artifacts (Admin Settings > Features > Artifacts, `ENABLE_ARTIFACTS`) are off by default;
`switch_artifacts` flips the switch. `create_artifact` accepts either a raw `operations` list or
a `{path: content}` `files` map, `update_artifact` writes new versions, `share_artifact` updates
grants and `wait_until_artifact_state` / `wait_until_artifact_version` wait for browser actions
to settle on the server.
"""

from __future__ import annotations

import io
import time
import uuid

from PIL import Image

from harness.actors import Actor

ARTIFACTS = "/api/v1/artifacts"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_HTML = (
    "<!doctype html><html><head><title>App</title></head><body><h1>App</h1></body></html>"
)


def switch_artifacts(admin: Actor, on: bool, **settings) -> None:
    """Turn Artifacts on or off as the admin's Features page does, with any other `settings`."""
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(
            ADMIN_CONFIG, json={**current.json(), "ENABLE_ARTIFACTS": on, **settings}
        )
    assert saved.status_code == 200, saved.text
    assert saved.json()["ENABLE_ARTIFACTS"] is on, (
        f"the Artifacts switch did not take: {saved.text}"
    )


def put_op(path: str, content: str, **extra) -> dict:
    return {"op": "put", "path": path, "content": content, **extra}


def _put_operations(files: dict[str, str]) -> list[dict[str, str]]:
    return [{"op": "put", "path": path, "content": content} for path, content in files.items()]


def create_artifact(
    owner: Actor,
    title: str = "",
    operations: list[dict] | dict[str, str] | None = None,
    files: dict[str, str] | None = None,
    **fields,
) -> dict:
    if isinstance(operations, dict):
        ops = _put_operations(operations)
    elif operations is not None:
        ops = operations
    elif files is not None:
        ops = _put_operations(files)
    else:
        ops = [put_op("index.html", DEFAULT_HTML)]
    body = {
        "title": title or f"App {uuid.uuid4().hex[:8]}",
        "operations": ops,
        **fields,
    }
    with owner.client() as client:
        created = client.post(f"{ARTIFACTS}/create", json=body)
    assert created.status_code == 200, created.text
    return created.json()


def update_artifact(
    actor: Actor,
    artifact_id: str,
    expected_version_id: str,
    files: dict[str, str] | None = None,
    **fields,
) -> dict:
    payload = {"expected_version_id": expected_version_id, **fields}
    if files is not None:
        payload["operations"] = _put_operations(files)
    with actor.client() as client:
        updated = client.post(f"{ARTIFACTS}/{artifact_id}/update", json=payload)
    assert updated.status_code == 200, updated.text
    return updated.json()


def share_artifact(owner: Actor, artifact_id: str, grants: list[dict]) -> dict:
    with owner.client() as client:
        shared = client.post(
            f"{ARTIFACTS}/{artifact_id}/access/update",
            json={"access_grants": grants},
        )
    assert shared.status_code == 200, shared.text
    return shared.json()


def get_artifact(actor: Actor, artifact_id: str) -> dict:
    with actor.client() as client:
        response = client.get(f"{ARTIFACTS}/{artifact_id}")
    assert response.status_code == 200, response.text
    return response.json()


def stored_artifact_state(actor: Actor, artifact_id: str) -> dict:
    with actor.client() as client:
        response = client.get(f"{ARTIFACTS}/{artifact_id}/state")
    assert response.status_code == 200, response.text
    return response.json()


def wait_until_artifact_state(actor: Actor, artifact_id: str, check, timeout: float = 10.0) -> dict:
    """The stored artifact state once `check(state)` holds, or as it is when the wait ends."""
    deadline = time.monotonic() + timeout
    state = stored_artifact_state(actor, artifact_id)
    while not check(state) and time.monotonic() < deadline:
        time.sleep(0.15)
        state = stored_artifact_state(actor, artifact_id)
    return state


def wait_until_artifact_version(
    actor: Actor, artifact_id: str, check, timeout: float = 10.0
) -> dict:
    """The stored artifact once `check(artifact)` holds, or as it is when the wait ends."""
    deadline = time.monotonic() + timeout
    artifact = get_artifact(actor, artifact_id)
    while not check(artifact) and time.monotonic() < deadline:
        time.sleep(0.15)
        artifact = get_artifact(actor, artifact_id)
    return artifact


def tiny_png() -> bytes:
    """A minimal valid PNG image for preview upload checks."""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=(24, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()
