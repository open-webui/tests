"""Regression: a large model profile image was carried by every read of the model.

Issue open-webui/open-webui#34656, fixed on dev in a17581475 (PR #34657 was closed for it).

A profile image picked in the model editor was stored as base64 text inside the model's settings,
so an animated GIF of a few MB was read, parsed and sent back on every read of the model. Now the
model keeps only a `/api/v1/files/<id>/content` link, every save checks that the saver can read the
file, and the picture is served only when its type is one PROFILE_IMAGE_ALLOWED_MIME_TYPES allows.
Before it, the server dropped such a link on save, so the model fell back to the default logo.

Over HTTP the fix shows as: a model saved with a file link to a picture over 5 MiB keeps it, its
reads stay a few hundred bytes, its profile image route serves the file to whoever may read the
model and the default logo to anyone else, a file the saver cannot read is refused, a text file is
never served as the picture, and the export still carries the picture inline. A profile image saved
as a data URI keeps loading as before.

Since 376b1c4176 (PR #36644) a reader's browser keeps the picture, saved as a file link or as a
data URI, until it changes: it comes with an ETag and `Cache-Control: private, no-cache`, and a
reload with that ETag gets 304 with no body. After the owner picks another picture the old ETag
gets the new one, and once the reader loses access it gets the default logo, never 304.

Discriminates: passes on dev 9d19883f1, fails on 708e6642a, just before a17581475 (the file link is
dropped on save, so the model reads back without it, the reader gets the default logo, the foreign
file is accepted with 200 and the export carries no picture). The ETag test passes for both kinds
on dev 0ef83a734 and fails there with 376b1c4176 reverted (no `private, no-cache`, no 304). In a
backend copy, never answering 304 or keeping one ETag per model turns both kinds red.
"""

from __future__ import annotations

import base64
import io
import random
import uuid

import httpx
import pytest

from harness.access import grant, make_group
from harness.actors import Actor
from harness.upstream import MOCK_MODEL_ID

Image = pytest.importorskip("PIL.Image")

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

DEFAULT_LOGO = "/static/favicon.png"
# A model read carries its settings; with the picture inline it would be several MB.
MODEL_READ_LIMIT = 64 * 1024


def _large_animated_gif() -> bytes:
    """About 6 MB of noise frames, over the 5 MiB a background image may have."""
    noise = random.Random(7)
    frames = [
        Image.frombytes("L", (256, 256), noise.randbytes(256 * 256)).convert("P") for _ in range(70)
    ]
    buffer = io.BytesIO()
    frames[0].save(
        buffer, format="GIF", save_all=True, append_images=frames[1:], duration=80, loop=0
    )
    return buffer.getvalue()


LARGE_GIF = _large_animated_gif()


def _upload(client: httpx.Client, content: bytes, content_type: str = "image/gif") -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "false"},
        files={"file": ("mascot.gif", content, content_type)},
    )
    assert uploaded.status_code == 200, uploaded.text
    return f"/api/v1/files/{uploaded.json()['id']}/content"


def _model_form(model_id: str, profile_image_url: str, access_grants: list[dict]) -> dict:
    return {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": "Harbour mascot",
        "meta": {"profile_image_url": profile_image_url},
        "params": {},
        "access_grants": access_grants,
    }


def _create(actor: Actor, profile_image_url: str, access_grants: list[dict] = ()) -> str:
    model_id = f"mascot-{uuid.uuid4().hex[:8]}"
    with actor.client() as client:
        created = client.post(
            "/api/v1/models/create",
            json=_model_form(model_id, profile_image_url, list(access_grants)),
        )
    assert created.status_code == 200, created.text
    return model_id


def _profile_image(actor: Actor, model_id: str, etag: str | None = None) -> httpx.Response:
    headers = {"If-None-Match": etag} if etag else {}
    with actor.client() as client:
        return client.get(
            "/api/v1/models/model/profile/image", params={"id": model_id}, headers=headers
        )


def _assert_serves(response: httpx.Response, content: bytes, content_type: str, who: str) -> None:
    assert response.status_code == 200, (
        f"{who} got {response.status_code} {response.headers.get('location')} "
        "instead of the model's profile image"
    )
    assert response.headers["content-type"] == content_type
    assert response.content == content, f"{who} got {len(response.content)} other bytes"


def test_a_profile_image_saved_as_a_file_loads_and_stays_out_of_model_reads(admin, make_user):
    reader, stranger = make_user(), make_user()
    with admin.client() as client:
        file_url = _upload(client, LARGE_GIF)
    model_id = _create(admin, file_url, [grant("user", reader.id, "read")])

    with reader.client() as client:
        read = client.get("/api/v1/models/model", params={"id": model_id})
        file_for_reader = client.get(file_url)
    assert read.status_code == 200, read.text
    stored = read.json()["meta"].get("profile_image_url")
    assert stored == file_url, f"the model was saved without its profile image file: {stored!r}"
    assert len(read.content) < MODEL_READ_LIMIT, (
        f"reading the model sent {len(read.content)} bytes for a {len(LARGE_GIF)}-byte picture"
    )
    _assert_serves(_profile_image(reader, model_id), LARGE_GIF, "image/gif", "a reader")
    _assert_serves(_profile_image(admin, model_id), LARGE_GIF, "image/gif", "the owner")
    assert file_for_reader.status_code == 200, "a reader of the model cannot open its picture"

    denied = _profile_image(stranger, model_id)
    assert denied.status_code == 302 and denied.headers["location"] == DEFAULT_LOGO, (
        f"someone without access got {denied.status_code} instead of the default logo"
    )
    with stranger.client() as client:
        opened = client.get(file_url)
    assert opened.status_code != 200, "someone without access to the model opened its picture"


def test_a_foreign_file_or_a_disallowed_type_is_refused_as_a_profile_image(admin, make_user):
    builder = make_user()
    make_group(admin, [builder], permissions={"workspace": {"models": True}})
    with admin.client() as client:
        foreign_url = _upload(client, LARGE_GIF)
    with builder.client() as client:
        own_url = _upload(client, LARGE_GIF)
        notes_url = _upload(client, b"plain notes", "text/plain")
    model_id = _create(builder, own_url)

    with builder.client() as client:
        attempts = {
            "create": client.post(
                "/api/v1/models/create",
                json=_model_form(f"mascot-{uuid.uuid4().hex[:8]}", foreign_url, []),
            ),
            "update": client.post(
                "/api/v1/models/model/update",
                params={"id": model_id},
                json=_model_form(model_id, foreign_url, []),
            ),
        }
        notes_model_id = f"mascot-{uuid.uuid4().hex[:8]}"
        notes = client.post(
            "/api/v1/models/create", json=_model_form(notes_model_id, notes_url, [])
        )
        kept = client.get("/api/v1/models/model", params={"id": model_id}).json()
    refused = {route: response.status_code for route, response in attempts.items()}
    assert refused == {"create": 403, "update": 403}, (
        f"saving someone else's file as a profile image was answered {refused}"
    )
    assert kept["meta"]["profile_image_url"] == own_url
    # A text file is either refused on save or never served as the picture.
    assert notes.status_code in (200, 400), notes.text
    if notes.status_code == 200:
        served = _profile_image(builder, notes_model_id)
        assert served.status_code == 302 and served.headers["location"] == DEFAULT_LOGO, (
            f"a text file saved as a profile image was served: {served.status_code} "
            f"{served.headers.get('content-type')}"
        )


def test_an_export_carries_the_picture_inline_and_a_data_uri_still_loads(admin):
    with admin.client() as client:
        file_model = _create(admin, _upload(client, LARGE_GIF))
    inline_url = "data:image/gif;base64," + base64.b64encode(LARGE_GIF).decode()
    inline_model = _create(admin, inline_url)

    with admin.client() as client:
        exported = client.get("/api/v1/models/export", params={"ids": [file_model]})
    assert exported.status_code == 200, exported.text
    exported_url = exported.json()[0]["meta"].get("profile_image_url")
    assert exported_url == inline_url, (
        f"the export carries {str(exported_url)[:60]!r} instead of the picture inline"
    )
    _assert_serves(_profile_image(admin, inline_model), LARGE_GIF, "image/gif", "the owner")


def _small_gif(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="GIF")
    return buffer.getvalue()


def _picture_url(owner: Actor, content: bytes, saved_as: str) -> str:
    if saved_as == "data URI":
        return "data:image/gif;base64," + base64.b64encode(content).decode()
    with owner.client() as client:
        return _upload(client, content)


def _assert_revalidates(response: httpx.Response, content: bytes, who: str) -> str:
    """The picture as served to `who`, ready for the browser to ask again; returns its ETag."""
    _assert_serves(response, content, "image/gif", who)
    directives = {part.strip() for part in response.headers.get("cache-control", "").split(",")}
    assert {"private", "no-cache"} <= directives, (
        f"{who} got the picture with Cache-Control {response.headers.get('cache-control')!r}, "
        "so a changed picture can stay on screen or land in a shared cache"
    )
    etag = response.headers.get("etag")
    assert etag, f"{who} got the picture without an ETag, so every load downloads it again"
    return etag


@pytest.mark.parametrize("saved_as", ["file", "data URI"])
def test_a_model_picture_is_sent_again_only_once_it_changes_or_access_ends(
    admin, make_user, saved_as
):
    reader = make_user()
    reads = [grant("user", reader.id, "read")]
    first, second = _small_gif((200, 40, 40)), _small_gif((40, 40, 200))
    model_id = _create(admin, _picture_url(admin, first, saved_as), reads)

    etag = _assert_revalidates(_profile_image(reader, model_id), first, "a reader")
    unchanged = _profile_image(reader, model_id, etag)
    assert unchanged.status_code == 304 and unchanged.content == b"", (
        f"a reader reloading the unchanged picture with its ETag got HTTP "
        f"{unchanged.status_code} and {len(unchanged.content)} bytes instead of 304"
    )
    _assert_revalidates(_profile_image(reader, model_id, '"not-this-picture"'), first, "a reader")

    with admin.client() as client:
        updated = client.post(
            "/api/v1/models/model/update",
            params={"id": model_id},
            json=_model_form(model_id, _picture_url(admin, second, saved_as), reads),
        )
    assert updated.status_code == 200, updated.text
    changed = _profile_image(reader, model_id, etag)
    new_etag = _assert_revalidates(changed, second, "a reader reloading after the change")
    assert new_etag != etag, "the changed picture kept the old picture's ETag"

    with admin.client() as client:
        revoked = client.post(
            "/api/v1/models/model/access/update",
            json={"id": model_id, "name": "Harbour mascot", "access_grants": []},
        )
    assert revoked.status_code == 200, revoked.text
    after_revoke = _profile_image(reader, model_id, new_etag)
    assert after_revoke.status_code == 302 and after_revoke.headers["location"] == DEFAULT_LOGO, (
        f"a former reader reloading with the picture's ETag got HTTP {after_revoke.status_code} "
        f"{after_revoke.headers.get('location')} instead of the default logo, so their browser "
        "keeps showing a picture they can no longer see"
    )
