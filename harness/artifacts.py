"""Artifacts over the API: enabling the feature, creating pages and building file operations.

Artifacts (Admin Settings > Features > Artifacts, `ENABLE_ARTIFACTS`) are off by default;
`switch_artifacts` flips the switch. `create_artifact` adds a page with a valid `index.html` and
any extra operations or fields, and `put_op` builds a file write operation.
"""

from __future__ import annotations

import io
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


def create_artifact(
    owner: Actor,
    title: str = "",
    operations: list[dict] | None = None,
    **fields,
) -> dict:
    body = {
        "title": title or f"App {uuid.uuid4().hex[:8]}",
        "operations": operations
        if operations is not None
        else [put_op("index.html", DEFAULT_HTML)],
        **fields,
    }
    with owner.client() as client:
        created = client.post(f"{ARTIFACTS}/create", json=body)
    assert created.status_code == 200, created.text
    return created.json()


def tiny_png() -> bytes:
    """A minimal valid PNG image for preview upload checks."""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=(24, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()
