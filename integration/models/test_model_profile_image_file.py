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

Since 329d64b07b and 64c64629b5 a model never shows another account's file. A profile image,
background or voice avatar saved from someone else's file (a builder reusing a picture shared with
them, a writer saving their own upload into the owner's model by update or import) becomes a copy
owned by the model's owner. The picture stays when the source is unshared or deleted, and the
model's readers see only the copy, never the source file. Since 6fe65be59b (PR #36749), each copy
gets a file extension matching its actual type (the image subtype for profile and background images,
`.vrm` for the voice avatar and `.vrma` for state and gesture animations), replacing any missing or
mismatched extension while leaving the source file unchanged.

Discriminates: passes on dev 9d19883f1, fails on 708e6642a, just before a17581475 (the file link is
dropped on save, so the model reads back without it, the reader gets the default logo, the foreign
file is accepted with 200 and the export carries no picture). The ETag test passes for both kinds
on dev 0ef83a734 and fails there with 376b1c4176 reverted (no `private, no-cache`, no 304). In a
backend copy, never answering 304 or keeping one ETag per model turns both kinds red. The copy
tests pass on dev 929085ab46 and fail on 5b32954a7d, before 329d64b07b (the builder's model points
at the owner's file, the writer's background stays the writer's). In a backend copy of 929085ab46,
never copying turns all five red, and copying to the saver instead of the model's owner turns both
writer cases red. The copy extension test passes on v0.14.3 (c1314f8247) and fails on a backend
copy with 6fe65be59b reverted (copies keep their source's `.bin`, `.png` or missing extension).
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
from harness.voice_avatars import animation, avatar, upload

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


def _upload(
    client: httpx.Client,
    content: bytes,
    content_type: str = "image/gif",
    filename: str = "mascot.gif",
) -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "false"},
        files={"file": (filename, content, content_type)},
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


PICTURE_KINDS = ["profile image", "background image", "voice avatar"]
MODEL_BUILDER = {"workspace": {"models": True, "models_import": True}}


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _file_id(url: str) -> str:
    return url.split("/")[-2]


def _upload_picture(actor: Actor, kind: str) -> dict[str, bytes]:
    """The files of one `kind` of model picture, uploaded by `actor`, by file id."""
    if kind == "voice avatar":
        contents = [avatar(), animation()]
        return {
            upload(actor, name, content): content
            for name, content in zip(["pilot.vrm", "idle.vrma"], contents)
        }
    content = _png((20, 90, 160))
    with actor.client() as client:
        return {_file_id(_upload(client, content, "image/png")): content}


def _picture_meta(kind: str, file_ids: list[str]) -> dict:
    if kind == "voice avatar":
        avatar_id, idle_id = file_ids
        return {"voice_avatar": {"file_id": avatar_id, "states": {"idle": {"file_id": idle_id}}}}
    field = "profile_image_url" if kind == "profile image" else "background_image_url"
    return {field: f"/api/v1/files/{file_ids[0]}/content"}


def _picture_files(kind: str, meta: dict) -> list[str]:
    """The file ids a stored model shows as its `kind` of picture, in `_picture_meta` order."""
    if kind == "voice avatar":
        saved = meta.get("voice_avatar") or {}
        idle = (saved.get("states") or {}).get("idle") or {}
        return [saved.get("file_id"), idle.get("file_id")]
    field = "profile_image_url" if kind == "profile image" else "background_image_url"
    url = meta.get(field) or ""
    return [_file_id(url)] if url.startswith("/api/v1/files/") else [url]


def _create_with(actor: Actor, meta: dict, access_grants: list[dict]) -> str:
    model_id = f"mascot-{uuid.uuid4().hex[:8]}"
    form = {**_model_form(model_id, "", access_grants), "meta": meta}
    with actor.client() as client:
        created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text
    return model_id


def _stored_meta(actor: Actor, model_id: str) -> dict:
    with actor.client() as client:
        read = client.get("/api/v1/models/model", params={"id": model_id})
    assert read.status_code == 200, read.text
    return read.json()["meta"]


def _file_record(admin: Actor, file_id: str) -> dict | None:
    with admin.client() as client:
        found = client.get(f"/api/v1/files/{file_id}")
    return found.json() if found.status_code == 200 else None


def _owner_of(admin: Actor, file_id: str) -> str | None:
    record = _file_record(admin, file_id)
    return record["user_id"] if record else None


def _set_grants(owner: Actor, model_id: str, access_grants: list[dict]) -> None:
    with owner.client() as client:
        updated = client.post(
            "/api/v1/models/model/access/update",
            json={"id": model_id, "name": "Harbour mascot", "access_grants": access_grants},
        )
    assert updated.status_code == 200, updated.text


def _open_picture(actor: Actor, kind: str, model_id: str, file_id: str) -> httpx.Response:
    """The picture as the page loads it: the model's profile image route, else the file itself."""
    if kind == "profile image":
        return _profile_image(actor, model_id)
    with actor.client() as client:
        return client.get(f"/api/v1/files/{file_id}/content")


def _file_content(actor: Actor, file_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(f"/api/v1/files/{file_id}/content")


@pytest.mark.parametrize("kind", PICTURE_KINDS)
def test_a_model_saved_with_a_picture_shared_with_the_builder_keeps_it_after_the_unshare(
    admin, make_user, kind
):
    owner, builder, reader = make_user(), make_user(), make_user()
    make_group(admin, [owner, builder], permissions=MODEL_BUILDER)
    originals = _upload_picture(owner, kind)
    shared_model = _create_with(
        owner, _picture_meta(kind, list(originals)), [grant("user", builder.id, "read")]
    )
    builders_model = _create_with(
        builder, _picture_meta(kind, list(originals)), [grant("user", reader.id, "read")]
    )

    copies = _picture_files(kind, _stored_meta(builder, builders_model))
    assert len(copies) == len(originals) and not set(copies) & set(originals), (
        f"the builder's model still shows the {kind} from the other account's files {copies}, "
        "so it breaks once that account stops sharing it"
    )
    owners = {copy_id: _owner_of(admin, copy_id) for copy_id in copies}
    assert set(owners.values()) == {builder.id}, (
        f"the {kind} copies of the builder's model are owned by {owners}, not by the builder"
    )
    expected_names = ["pilot.vrm", "idle.vrma"] if kind == "voice avatar" else ["mascot.png"]
    copy_names = [(_file_record(admin, copy_id) or {}).get("filename") for copy_id in copies]
    assert copy_names == expected_names, (
        f"the {kind} copies got filenames {copy_names}, expected {expected_names} (#36749)"
    )

    _set_grants(owner, shared_model, [])
    for original_id in originals:
        assert _file_content(builder, original_id).status_code != 200, (
            f"the builder still opens the owner's {kind} after the owner stopped sharing it"
        )
    for who, actor in (("the builder", builder), ("the builder's reader", reader)):
        for copy_id, content in zip(copies, originals.values()):
            shown = _open_picture(actor, kind, builders_model, copy_id)
            assert shown.status_code == 200 and shown.content == content, (
                f"{who} got HTTP {shown.status_code} with {len(shown.content)} other bytes for "
                f"the {kind} of the builder's model once its source was unshared"
            )
    for original_id in originals:
        leaked = _file_content(reader, original_id)
        assert leaked.status_code == 404, (
            f"the builder's reader opened the owner's original {kind} with HTTP "
            f"{leaked.status_code}, a file nobody shared with them"
        )


@pytest.mark.parametrize("route", ["update", "import"])
def test_a_writers_background_stays_on_the_model_after_the_writer_leaves(admin, make_user, route):
    owner, writer, reader = make_user(), make_user(), make_user()
    make_group(admin, [owner, writer], permissions=MODEL_BUILDER)
    readers = [grant("user", reader.id, "read")]
    writers = [grant("user", writer.id, "read"), grant("user", writer.id, "write")]
    model_id = _create_with(owner, {}, readers + writers)
    background = _png((30, 120, 60))

    with writer.client() as client:
        if route == "update":
            uploaded = _upload(client, background, "image/png")
            form = {**_model_form(model_id, "", []), "meta": {"background_image_url": uploaded}}
            saved = client.post("/api/v1/models/model/update", params={"id": model_id}, json=form)
        else:
            encoded = "data:image/png;base64," + base64.b64encode(background).decode()
            form = {**_model_form(model_id, "", []), "background_image_data": encoded}
            del form["meta"]["profile_image_url"]
            saved = client.post("/api/v1/models/import", json={"models": [form]})
    assert saved.status_code == 200, saved.text
    stored_url = _stored_meta(owner, model_id).get("background_image_url") or ""
    assert stored_url.startswith("/api/v1/files/"), (
        f"the {route} saved no background: {stored_url!r}"
    )
    stored_owner = _owner_of(admin, _file_id(stored_url))
    assert stored_owner == owner.id, (
        f"the background the writer saved by {route} is a file of {stored_owner}, not of the "
        f"model's owner {owner.id}, so the model's readers lose it when the writer does"
    )

    if route == "update":
        leaked = _file_content(reader, _file_id(uploaded))
        assert leaked.status_code == 404, (
            f"the reader opened the writer's own upload with HTTP {leaked.status_code}"
        )

    _set_grants(owner, model_id, readers)
    with writer.client() as client:
        listed = client.get("/api/v1/files/", params={"content": "false"})
        assert listed.status_code == 200, listed.text
        own_files = [item["id"] for item in listed.json()["items"]]
        assert own_files, f"the writer's {route} left them no upload to delete"
        for file_id in own_files:
            deleted = client.delete(f"/api/v1/files/{file_id}")
            assert deleted.status_code == 200, deleted.text

    assert _stored_meta(reader, model_id).get("background_image_url") == stored_url
    shown = _file_content(reader, _file_id(stored_url))
    assert shown.status_code == 200 and shown.content == background, (
        f"a reader got HTTP {shown.status_code} with {len(shown.content)} other bytes for the "
        f"background a former writer saved by {route} and then deleted"
    )


def test_copied_model_assets_get_extensions_matching_their_type(admin, make_user):
    owner, builder = make_user(), make_user()
    make_group(admin, [owner, builder], permissions=MODEL_BUILDER)
    png_bytes = _png((20, 90, 160))
    jpeg_bytes = _jpeg((160, 70, 30))

    with owner.client() as client:
        portrait_url = _upload(client, png_bytes, "image/png", filename="portrait.bin")
        backdrop_url = _upload(
            client, png_bytes, "application/octet-stream", filename="backdrop.bin"
        )
    avatar_id = upload(owner, "pilot", avatar())
    idle_id = upload(owner, "idle.bin", animation())
    wave_id = upload(owner, "wave.bin", animation())

    shared_meta = {
        "profile_image_url": portrait_url,
        "background_image_url": backdrop_url,
        "voice_avatar": {
            "file_id": avatar_id,
            "states": {"idle": {"file_id": idle_id}},
            "gestures": [{"name": "wave", "description": "Wave hello.", "file_id": wave_id}],
        },
    }
    owner_model = _create_with(
        owner,
        shared_meta,
        [grant("user", builder.id, "read"), grant("user", builder.id, "write")],
    )
    builders_model = _create_with(builder, shared_meta, [])

    copied = _stored_meta(builder, builders_model)
    copied_avatar = copied["voice_avatar"]
    expected = [
        (
            "profile image",
            _file_id(portrait_url),
            _file_id(copied["profile_image_url"]),
            "portrait.bin",
            "portrait.png",
            "image/png",
        ),
        (
            "background image",
            _file_id(backdrop_url),
            _file_id(copied["background_image_url"]),
            "backdrop.bin",
            "backdrop.png",
            "image/png",
        ),
        ("voice avatar", avatar_id, copied_avatar["file_id"], "pilot", "pilot.vrm", None),
        (
            "state animation",
            idle_id,
            copied_avatar["states"]["idle"]["file_id"],
            "idle.bin",
            "idle.vrma",
            None,
        ),
        (
            "gesture animation",
            wave_id,
            copied_avatar["gestures"][0]["file_id"],
            "wave.bin",
            "wave.vrma",
            None,
        ),
    ]
    failures = []
    for slot, original_id, copy_id, original_name, expected_name, expected_mime in expected:
        assert copy_id != original_id, f"{slot} was not copied for the builder"
        copy_record = _file_record(admin, copy_id)
        original_record = _file_record(admin, original_id)
        assert copy_record is not None and copy_record["user_id"] == builder.id
        if copy_record["filename"] != expected_name:
            failures.append(
                f"copied {slot} got filename {copy_record['filename']!r} "
                f"instead of {expected_name!r} (#36749)"
            )
        if expected_mime is not None:
            actual_mime = (copy_record.get("meta") or {}).get("content_type")
            assert actual_mime == expected_mime, f"copied {slot} kept content_type {actual_mime!r}"
        assert original_record is not None and original_record["filename"] == original_name, (
            f"copying renamed the owner's original {slot} to {original_record['filename']!r}"
        )

    # Writer updating the owner's model with missing or mismatched JPEG names copies for the owner.
    with builder.client() as client:
        jpeg_profile_url = _upload(client, jpeg_bytes, "image/jpeg", filename="photo")
        jpeg_bg_url = _upload(client, jpeg_bytes, "image/png", filename="scene.png")
        updated_form = {
            **_model_form(owner_model, "", []),
            "meta": {
                "profile_image_url": jpeg_profile_url,
                "background_image_url": jpeg_bg_url,
            },
        }
        updated = client.post(
            "/api/v1/models/model/update", params={"id": owner_model}, json=updated_form
        )
    assert updated.status_code == 200, updated.text
    owner_meta = _stored_meta(owner, owner_model)
    profile_copy = _file_record(admin, _file_id(owner_meta["profile_image_url"]))
    bg_copy = _file_record(admin, _file_id(owner_meta["background_image_url"]))
    assert profile_copy is not None and profile_copy["user_id"] == owner.id
    if profile_copy["filename"] != "photo.jpeg":
        failures.append(
            f"copied JPEG profile image got filename {profile_copy['filename']!r} (#36749)"
        )
    assert bg_copy is not None and bg_copy["user_id"] == owner.id
    if bg_copy["filename"] != "scene.jpeg":
        failures.append(
            f"copied JPEG background image got filename {bg_copy['filename']!r} (#36749)"
        )
    assert (bg_copy.get("meta") or {}).get("content_type") == "image/jpeg"
    assert not failures, "\n".join(failures)
