"""Journey: what a signed-in person changes and reads about their own account.

The account settings save a profile (name, picture, bio, gender, date of birth), a profile banner
(PNG, JPEG, WebP or GIF served back with `nosniff`, replaced cleanly with the old file removed and
cleared on delete), a status (emoji, message, expiry) that others see on the person's profile card,
free-form info that each save merges into, and user variables that a system prompt reads as
`{{user.variables.<key>}}`. The usage page sums the account's own chats and messages, tokens
included, tracks `period_chats` within the chosen window and `first_message_at` across the account's
lifetime for yearly export ranges, and the chat statistics list its own chats. None of the write
routes takes an account id, so each only ever reads or writes the caller's account: a second person
saving the same things leaves the first one's untouched, and signed-out or pending accounts are
refused. The status routes are refused while the admin has switched user status off.

Since 376b1c4176 (PR #36644) another person's browser keeps the picture and the banner until they
change: both come back with an ETag and `Cache-Control: private, no-cache`, and a reload with that
ETag gets 304 with no body. A reload after a change, after a reset to the default picture or after
the banner is removed gets the new state, never 304.

Fix fb2276baeb (PR #36943) wired `ENABLE_PASSWORD_CHANGE_FORM` into `/api/v1/auths/admin/config`,
so toggling it updates `features.enable_password_change_form` in `/api/config` live without
restarting.

Discriminates: in a backend copy, merging the saved info into an empty dict instead of the stored
one turns the info test red, rendering user variables from an empty dict turns the system-prompt
test red, counting the usage of every account instead of the caller's turns the usage test red,
dropping `X-Content-Type-Options: nosniff` or skipping `validate_background_image` turns the
profile banner tests red, and returning lifetime `total_chats` for `period_chats` or `None` for
`first_message_at` turns the usage period test red. The picture test and the banner tests pass
on dev 0ef83a734 and fail there with 376b1c4176 reverted (neither comes `private, no-cache` and
no reload gets 304). In a backend copy, never answering 304 or keeping one ETag per person turns
the picture test and the banner replace test red. With fb2276baeb reverted, toggling
`ENABLE_PASSWORD_CHANGE_FORM` in admin config fails its test.
"""

from __future__ import annotations

import base64
import io
import json
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from harness import upstream as reply
from harness.chat import ask
from harness.chat_history import seed_chat
from harness.upstream import MOCK_MODEL_ID

Image = pytest.importorskip("PIL.Image")

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
ADMIN_CONFIG = "/api/v1/auths/admin/config"
BANNER_MAX_BYTES = 5 * 1024 * 1024


def session(actor) -> dict:
    with actor.client() as client:
        answer = client.get("/api/v1/auths/")
    answer.raise_for_status()
    return answer.json()


def save_profile(actor, **changes):
    form = {"name": actor.name, "profile_image_url": "/user.png", **changes}
    with actor.client() as client:
        return client.post("/api/v1/auths/update/profile", json=form)


# --------------------------------------------------------------------------- profile


def test_a_saved_profile_is_what_the_session_reads_back(make_user):
    person, other = make_user(), make_user()

    saved = save_profile(
        person,
        name="Grace Harbour",
        profile_image_url=PNG_DATA_URL,
        bio="Keeps the lighthouse.",
        gender="female",
        date_of_birth="1990-04-12",
    )

    assert saved.status_code == 200, saved.text
    profile = session(person)
    assert (profile["name"], profile["bio"], profile["gender"], profile["date_of_birth"]) == (
        "Grace Harbour",
        "Keeps the lighthouse.",
        "female",
        "1990-04-12",
    )
    with other.client() as client:
        served = client.get(f"/api/v1/users/{person.id}/profile/image")
    assert served.headers["content-type"] == "image/png"
    assert served.headers.get("x-content-type-options") == "nosniff"
    assert served.content == base64.b64decode(PNG_DATA_URL.split(",", 1)[1])
    assert session(other)["name"] == other.name, "saving a profile changed another account"


@pytest.mark.parametrize(
    "picture", ["javascript:alert(1)", "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="]
)
def test_a_profile_with_an_unsafe_picture_is_refused_and_changes_nothing(make_user, picture):
    person = make_user()

    refused = save_profile(person, name="Renamed", profile_image_url=picture)

    assert refused.status_code == 422, refused.text
    assert session(person)["name"] == person.name


def test_a_pending_account_cannot_save_a_profile(make_user):
    pending = make_user(role="pending")
    assert save_profile(pending, name="Sneaky").status_code == 401


# ----------------------------------------------------------------- profile picture and banner


def _image_bytes(
    image_format: str,
    size: tuple[int, int] = (4, 4),
    color: tuple[int, int, int] = (30, 120, 200),
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=image_format)
    return buffer.getvalue()


def upload_banner(
    actor,
    content: bytes,
    *,
    filename: str = "banner.png",
    content_type: str = "image/png",
) -> httpx.Response:
    with actor.client() as client:
        return client.post(
            "/api/v1/users/user/profile/banner",
            files={"file": (filename, content, content_type)},
        )


def delete_banner(actor) -> httpx.Response:
    with actor.client() as client:
        return client.delete("/api/v1/users/user/profile/banner")


def read_banner(actor, user_id: str, etag: str | None = None) -> httpx.Response:
    headers = {"If-None-Match": etag} if etag else {}
    with actor.client() as client:
        return client.get(f"/api/v1/users/{user_id}/profile/banner", headers=headers)


def _cache_directives(response: httpx.Response) -> set[str]:
    return {part.strip() for part in response.headers.get("cache-control", "").split(",")}


def _assert_image_served(
    response: httpx.Response,
    expected_bytes: bytes,
    expected_type: str,
    who: str,
    what: str = "profile banner",
) -> None:
    assert response.status_code == 200, (
        f"{who} got HTTP {response.status_code} instead of the {what}: {response.text}"
    )
    assert response.headers["content-type"] == expected_type, (
        f"{who} got content-type {response.headers.get('content-type')!r}, "
        f"expected {expected_type!r}"
    )
    assert response.headers.get("x-content-type-options") == "nosniff", (
        f"{who} received the {what} without X-Content-Type-Options: nosniff "
        f"({dict(response.headers)})"
    )
    # private keeps it out of shared caches; no-cache has the browser ask before reusing it
    assert {"private", "no-cache"} <= _cache_directives(response), (
        f"{who} received the {what} with Cache-Control "
        f"{response.headers.get('cache-control')!r}, so a changed one can stay on screen or "
        "land in a shared cache"
    )
    assert response.headers.get("etag"), (
        f"{who} received the {what} without an ETag, so every load downloads it again"
    )
    assert response.content == expected_bytes, (
        f"{who} received {len(response.content)} {what} bytes, expected {len(expected_bytes)}"
    )


def _assert_not_modified(response: httpx.Response, what: str) -> None:
    assert response.status_code == 304 and response.content == b"", (
        f"a reload of the unchanged {what} with its ETag got HTTP {response.status_code} and "
        f"{len(response.content)} bytes instead of 304, so the browser downloads it again"
    )


def read_picture(actor, user_id: str, etag: str | None = None) -> httpx.Response:
    headers = {"If-None-Match": etag} if etag else {}
    with actor.client() as client:
        return client.get(f"/api/v1/users/{user_id}/profile/image", headers=headers)


def _data_url(content: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(content).decode()


def test_a_profile_picture_is_sent_again_only_once_it_changes(make_user):
    person, other = make_user(), make_user()
    first = _image_bytes("PNG", color=(200, 40, 40))
    second = _image_bytes("PNG", color=(40, 40, 200))
    assert save_profile(person, profile_image_url=_data_url(first)).status_code == 200

    loaded = read_picture(other, person.id)
    _assert_image_served(loaded, first, "image/png", "another user", "profile picture")
    etag = loaded.headers["etag"]
    _assert_not_modified(read_picture(other, person.id, etag), "profile picture")
    _assert_image_served(
        read_picture(other, person.id, '"not-this-picture"'),
        first,
        "image/png",
        "a reload with a wrong ETag",
        "profile picture",
    )

    assert save_profile(person, profile_image_url=_data_url(second)).status_code == 200
    changed = read_picture(other, person.id, etag)
    _assert_image_served(
        changed, second, "image/png", "a reload after the change", "profile picture"
    )
    assert changed.headers["etag"] != etag, "a changed picture kept the old picture's ETag"
    _assert_not_modified(read_picture(other, person.id, changed.headers["etag"]), "profile picture")

    assert save_profile(person, profile_image_url="/user.png").status_code == 200
    reset = read_picture(other, person.id, changed.headers["etag"])
    assert reset.status_code == 200 and reset.content not in (b"", second), (
        f"after the person went back to the default picture, a reload with the old ETag got "
        f"HTTP {reset.status_code} with {len(reset.content)} bytes instead of the default picture"
    )


def test_a_profile_banner_can_be_uploaded_replaced_and_removed(make_user):
    person, other = make_user(), make_user()

    assert session(person)["profile_banner_image_url"] is None
    with other.client() as client:
        card = client.get(f"/api/v1/users/{person.id}/info")
    assert card.status_code == 200, card.text
    assert card.json()["profile_banner_image_url"] is None
    assert read_banner(person, person.id).status_code == 404
    assert read_banner(person, "no-such-user-id").status_code == 404

    variants = [
        # Declared as text/html to verify the server sniffs real image bytes, not the upload header.
        ("PNG", "image/png", "spoofed.html", "text/html", (20, 90, 180)),
        ("JPEG", "image/jpeg", "banner.jpg", "image/jpeg", (180, 70, 40)),
        ("WEBP", "image/webp", "banner.webp", "image/webp", (40, 150, 90)),
        ("GIF", "image/gif", "banner.gif", "image/gif", (140, 60, 160)),
    ]
    previous_url: str | None = None
    previous_etag: str | None = None
    last_bytes = b""
    last_type = ""

    for image_format, expected_type, filename, declared_type, color in variants:
        payload = _image_bytes(image_format, color=color)
        uploaded = upload_banner(person, payload, filename=filename, content_type=declared_type)
        assert uploaded.status_code == 200, f"uploading {image_format} failed: {uploaded.text}"
        banner_url = uploaded.json()["profile_banner_image_url"]
        assert banner_url and banner_url.startswith("/api/v1/files/"), banner_url
        assert banner_url != previous_url
        assert session(person)["profile_banner_image_url"] == banner_url
        with other.client() as client:
            other_card = client.get(f"/api/v1/users/{person.id}/info")
        assert other_card.status_code == 200, other_card.text
        assert other_card.json()["profile_banner_image_url"] == banner_url

        _assert_image_served(read_banner(person, person.id), payload, expected_type, "the owner")
        served_to_other = read_banner(other, person.id)
        _assert_image_served(served_to_other, payload, expected_type, "another user")
        etag = served_to_other.headers["etag"]
        _assert_not_modified(read_banner(other, person.id, etag), "profile banner")

        if previous_url:
            with person.client() as client:
                stale_file = client.get(previous_url)
            assert stale_file.status_code == 404, (
                f"replacing the banner kept the old file accessible: HTTP {stale_file.status_code}"
            )
            _assert_image_served(
                read_banner(other, person.id, previous_etag),
                payload,
                expected_type,
                "a reload with the replaced banner's ETag",
            )
            assert etag != previous_etag, "a replaced banner kept the old banner's ETag"

        assert session(other)["profile_banner_image_url"] is None
        assert read_banner(other, other.id).status_code == 404
        previous_url, previous_etag = banner_url, etag
        last_bytes, last_type = payload, expected_type

    assert save_profile(person, bio="Keeps their banner on profile save.").status_code == 200
    assert session(person)["profile_banner_image_url"] == previous_url
    _assert_image_served(
        read_banner(person, person.id), last_bytes, last_type, "after profile save"
    )
    _assert_image_served(
        read_banner(other, person.id, '"not-this-banner"'),
        last_bytes,
        last_type,
        "a reload with a wrong ETag",
    )

    removed = delete_banner(person)
    assert removed.status_code == 200, removed.text
    assert removed.json()["profile_banner_image_url"] is None
    assert session(person)["profile_banner_image_url"] is None
    with other.client() as client:
        cleared_card = client.get(f"/api/v1/users/{person.id}/info")
    assert cleared_card.status_code == 200, cleared_card.text
    assert cleared_card.json()["profile_banner_image_url"] is None
    assert read_banner(person, person.id).status_code == 404
    assert read_banner(other, person.id).status_code == 404
    removed_reload = read_banner(other, person.id, previous_etag)
    assert removed_reload.status_code == 404, (
        f"a reload of the removed banner with its ETag got HTTP {removed_reload.status_code}, "
        "so the browser keeps showing it"
    )
    with person.client() as client:
        assert client.get(previous_url).status_code == 404

    removed_again = delete_banner(person)
    assert removed_again.status_code == 200, removed_again.text
    assert removed_again.json()["profile_banner_image_url"] is None


def test_invalid_unsafe_or_oversized_profile_banners_are_refused_and_keep_the_saved_one(make_user):
    person = make_user()
    original = _image_bytes("PNG", color=(10, 80, 160))
    saved = upload_banner(person, original)
    assert saved.status_code == 200, saved.text
    original_url = saved.json()["profile_banner_image_url"]

    bad_uploads = [
        (
            "svg-as-png",
            b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
            "banner.png",
            "image/png",
        ),
        (
            "html",
            b"<html><body><script>alert(1)</script></body></html>",
            "banner.html",
            "text/html",
        ),
        ("plain-text", b"not an image at all", "banner.png", "image/png"),
        ("truncated-png", original[:24], "broken.png", "image/png"),
        ("unsupported-bmp", _image_bytes("BMP"), "banner.bmp", "image/bmp"),
        (
            "over-5-mib",
            original + (b"\x00" * (BANNER_MAX_BYTES + 1)),
            "huge.png",
            "image/png",
        ),
        # Solid 5001x5001 PNG compresses to ~30 KB but exceeds the 25-megapixel limit.
        ("over-25-megapixels", _image_bytes("PNG", size=(5001, 5001)), "bomb.png", "image/png"),
    ]

    for label, payload, filename, content_type in bad_uploads:
        refused = upload_banner(person, payload, filename=filename, content_type=content_type)
        assert refused.status_code == 400, (
            f"bad banner {label!r} was answered HTTP {refused.status_code}: {refused.text}"
        )

    assert session(person)["profile_banner_image_url"] == original_url
    _assert_image_served(read_banner(person, person.id), original, "image/png", "after refusals")


def test_profile_banner_access_control_isolates_accounts_and_refuses_unverified_callers(
    make_user, instance
):
    owner, other, pending = make_user(), make_user(), make_user(role="pending")
    owner_banner = _image_bytes("PNG", color=(25, 110, 195))
    other_banner = _image_bytes("JPEG", color=(190, 95, 30))

    uploaded = upload_banner(owner, owner_banner)
    assert uploaded.status_code == 200, uploaded.text
    owner_file_url = uploaded.json()["profile_banner_image_url"]
    owner_file_id = owner_file_url.split("/")[-2]

    _assert_image_served(read_banner(other, owner.id), owner_banner, "image/png", "another user")

    with other.client() as client:
        direct_read = client.get(owner_file_url)
        direct_delete = client.delete(f"/api/v1/files/{owner_file_id}")
        foreign_post = client.post(
            f"/api/v1/users/{owner.id}/profile/banner",
            files={"file": ("takeover.jpg", other_banner, "image/jpeg")},
        )
        foreign_delete = client.delete(f"/api/v1/users/{owner.id}/profile/banner")
    assert direct_read.status_code in (403, 404), (
        f"another user read the raw banner file directly: HTTP {direct_read.status_code}"
    )
    assert direct_delete.status_code in (403, 404), (
        f"another user deleted the owner's banner file: HTTP {direct_delete.status_code}"
    )
    assert foreign_post.status_code in (403, 404, 405), (
        f"POST to another user's banner route answered HTTP {foreign_post.status_code}"
    )
    assert foreign_delete.status_code in (403, 404, 405), (
        f"DELETE to another user's banner route answered HTTP {foreign_delete.status_code}"
    )

    other_upload = upload_banner(
        other, other_banner, filename="banner.jpg", content_type="image/jpeg"
    )
    assert other_upload.status_code == 200, other_upload.text
    assert delete_banner(other).status_code == 200

    with httpx.Client(base_url=instance.base_url, timeout=30.0) as anon:
        anon_get = anon.get(f"/api/v1/users/{owner.id}/profile/banner")
        anon_post = anon.post(
            "/api/v1/users/user/profile/banner",
            files={"file": ("banner.png", owner_banner, "image/png")},
        )
        anon_delete = anon.delete("/api/v1/users/user/profile/banner")
    assert anon_get.status_code in (401, 403), (
        f"signed-out GET answered HTTP {anon_get.status_code}"
    )
    assert anon_post.status_code in (401, 403), (
        f"signed-out POST answered HTTP {anon_post.status_code}"
    )
    assert anon_delete.status_code in (401, 403), (
        f"signed-out DELETE answered HTTP {anon_delete.status_code}"
    )

    assert read_banner(pending, owner.id).status_code == 401
    assert upload_banner(pending, owner_banner).status_code == 401
    assert delete_banner(pending).status_code == 401

    assert session(owner)["profile_banner_image_url"] == owner_file_url
    _assert_image_served(
        read_banner(owner, owner.id), owner_banner, "image/png", "owner afterwards"
    )


# --------------------------------------------------------------------------- status


def save_status(actor, **status):
    with actor.client() as client:
        return client.post("/api/v1/users/user/status/update", json=status)


def test_a_status_is_saved_for_the_account_and_shown_to_others(make_user):
    person, other = make_user(), make_user()

    saved = save_status(
        person, status_emoji="🛟", status_message="On the water", status_expires_at=4102444800
    )

    assert saved.status_code == 200, saved.text
    with person.client() as client:
        own = client.get("/api/v1/users/user/status").json()
    with other.client() as client:
        card = client.get(f"/api/v1/users/{person.id}/info").json()
        others_own = client.get("/api/v1/users/user/status").json()
    expected = ("🛟", "On the water", 4102444800)
    assert (own["status_emoji"], own["status_message"], own["status_expires_at"]) == expected
    assert (card["status_emoji"], card["status_message"], card["status_expires_at"]) == expected
    assert others_own["status_message"] is None, "saving a status changed another account"


def test_a_status_update_keeps_the_fields_it_leaves_out(make_user):
    person = make_user()
    save_status(person, status_emoji="⛵", status_message="Sailing").raise_for_status()

    save_status(person, status_message="Back on shore").raise_for_status()

    with person.client() as client:
        stored = client.get("/api/v1/users/user/status").json()
    assert (stored["status_emoji"], stored["status_message"]) == ("⛵", "Back on shore")


def test_status_routes_are_refused_while_user_status_is_off(admin, make_user, preserve):
    preserve("admin_config")
    person = make_user()
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        client.post(ADMIN_CONFIG, json={**current, "ENABLE_USER_STATUS": False}).raise_for_status()

    with person.client() as client:
        read = client.get("/api/v1/users/user/status")
    saved = save_status(person, status_message="hidden")

    assert (read.status_code, saved.status_code) == (403, 403)


# --------------------------------------------------------------------------- info


def save_info(actor, fields: dict) -> dict:
    with actor.client() as client:
        saved = client.post("/api/v1/users/user/info/update", json=fields)
    assert saved.status_code == 200, saved.text
    return saved.json()


def read_info(actor):
    with actor.client() as client:
        answer = client.get("/api/v1/users/user/info")
    answer.raise_for_status()
    return answer.json()


def test_saved_info_merges_into_what_is_stored(make_user):
    person, other = make_user(), make_user()

    save_info(person, {"location": "Harbour", "shift": "early"})
    merged = save_info(person, {"shift": "late", "desk": 4})

    assert merged == {"location": "Harbour", "shift": "late", "desk": 4}
    assert read_info(person) == merged
    others_info = read_info(other)
    assert not others_info, f"saving info changed another account: {others_info}"


# --------------------------------------------------------------------------- variables


def save_variables(actor, variables):
    with actor.client() as client:
        return client.post("/api/v1/users/user/variables/update", json={"variables": variables})


def read_variables(actor) -> dict:
    with actor.client() as client:
        answer = client.get("/api/v1/users/user/variables")
    answer.raise_for_status()
    return answer.json()["variables"]


@pytest.mark.parametrize(
    "variables",
    [{"Team": "harbour"}, {"team name": "harbour"}, {"team": 4}, ["team"]],
    ids=["capital-key", "space-in-key", "number-value", "not-an-object"],
)
def test_invalid_variables_are_refused_and_keep_the_stored_ones(make_user, variables):
    person = make_user()
    save_variables(person, {"team": "harbour"}).raise_for_status()

    refused = save_variables(person, variables)

    assert refused.status_code in (400, 422), refused.text
    assert read_variables(person) == {"team": "harbour"}


def test_a_system_prompt_reads_the_callers_own_variables(make_user, upstream):
    person, other = make_user(), make_user()
    saved = save_variables(person, {"team": "harbour pilots", "shift": "line one\r\nline two"})
    assert saved.status_code == 200, saved.text
    assert saved.json()["variables"]["shift"] == "line one\nline two"
    system = {"role": "system", "content": "Team: [{{user.variables.team}}]"}

    prompt = "who am I?"
    upstream.queue(
        reply.text("ok", match=reply.answering(prompt)),
        reply.text("ok", match=reply.answering(prompt)),
    )
    with person.client() as client:
        ask(client, prompt, history=[system])
    with other.client() as client:
        ask(client, prompt, history=[system])

    sent = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    person_request, other_request = sent[-2:]
    assert person_request["messages"][0] == {"role": "system", "content": "Team: [harbour pilots]"}
    assert other_request["messages"][0] == {"role": "system", "content": "Team: []"}


# --------------------------------------------------------------------------- usage


def usage(actor, **params):
    with actor.client() as client:
        return client.get("/api/v1/users/usage", params=params)


def test_usage_counts_the_callers_own_chats_messages_and_tokens(make_user, upstream):
    person, other = make_user(), make_user()
    tokens = {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42}
    upstream.queue(
        reply.text("first answer", usage=tokens, match=reply.answering("first question")),
        reply.text("second answer", match=reply.answering("someone else's question")),
    )
    with other.client() as client:
        ask(client, "someone else's question")
    before_person = int(time.time())
    with person.client() as client:
        ask(client, "first question")
    after_person = int(time.time())

    answer = usage(person)

    assert answer.status_code == 200, answer.text
    body = answer.json()
    totals = body["totals"]
    counted = {
        key: totals[key]
        for key in (
            "total_chats",
            "period_chats",
            "messages",
            "user_messages",
            "assistant_messages",
            "models_used",
            "peak_daily_tokens",
        )
    }
    assert counted == {
        "total_chats": 1,
        "period_chats": 1,
        "messages": 2,
        "user_messages": 1,
        "assistant_messages": 1,
        "models_used": 1,
        "peak_daily_tokens": 42,
    }
    assert (totals["input_tokens"], totals["output_tokens"]) == (12, 30)
    assert totals["lifetime_tokens"] == 42
    assert totals["active_days"] >= 1
    assert isinstance(body["first_message_at"], int)
    assert before_person - 5 <= body["first_message_at"] <= after_person + 5, (
        f"first_message_at {body['first_message_at']} "
        f"outside [{before_person - 5}, {after_person + 5}]"
    )
    assert body["insights"]["most_used_model"] == MOCK_MODEL_ID
    assert body["top_models"] == [
        {
            "model_id": MOCK_MODEL_ID,
            "messages": 1,
            "input_tokens": 12,
            "output_tokens": 30,
            "total_tokens": 42,
        }
    ]
    assert sum(day["tokens"] for day in body["heatmap"]) == 42
    assert sum(day["messages"] for day in body["heatmap"]) == 2
    assert sum(week["messages"] for week in body["weekly_heatmap"]) == 2
    assert body["cumulative_heatmap"][-1]["tokens"] == 42
    assert body["cumulative_heatmap"][-1]["messages"] == 2

    empty_body = usage(make_user()).json()
    empty = empty_body["totals"]
    assert (
        empty["total_chats"],
        empty["period_chats"],
        empty["messages"],
        empty["lifetime_tokens"],
    ) == (0, 0, 0, 0)
    assert empty_body["first_message_at"] is None
    assert empty_body["top_models"] == []


def test_usage_period_filters_period_chats_and_keeps_lifetime_first_message_at(
    make_user, upstream, instance
):
    person, other = make_user(), make_user()
    # Pin past timestamps to noon UTC so date-bucket boundaries never depend on the wall clock.
    today_noon = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    old_ts = int((today_noon - timedelta(days=400)).timestamp())
    other_old_ts = int((today_noon - timedelta(days=460)).timestamp())

    with other.client() as client:
        seed_chat(
            client,
            [
                {"role": "user", "content": "other old prompt", "timestamp": other_old_ts},
                {
                    "role": "assistant",
                    "content": "other old reply",
                    "timestamp": other_old_ts + 10,
                    "usage": {"prompt_tokens": 300, "completion_tokens": 200, "total_tokens": 500},
                },
            ],
        )
    upstream.queue(
        reply.text(
            "other recent reply",
            usage={"prompt_tokens": 150, "completion_tokens": 150, "total_tokens": 300},
            match=reply.answering("other recent prompt"),
        ),
        reply.text(
            "turn one reply",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            match=reply.answering("turn one prompt"),
        ),
        reply.text(
            "turn two reply",
            usage={"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40},
            match=reply.answering("turn two prompt"),
        ),
    )
    with other.client() as client:
        ask(client, "other recent prompt")

    before_person = usage(person).json()
    assert before_person["first_message_at"] is None, (
        f"another user's history leaked into first_message_at: {before_person['first_message_at']}"
    )
    assert (before_person["totals"]["total_chats"], before_person["totals"]["period_chats"]) == (
        0,
        0,
    )

    historical_model = "historical-model"
    with person.client() as client:
        seed_chat(
            client,
            [
                {"role": "user", "content": "historical prompt", "timestamp": old_ts},
                {
                    "role": "assistant",
                    "content": "historical reply",
                    "timestamp": old_ts + 10,
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                },
            ],
            model=historical_model,
        )
        first_turn, _ = ask(client, "turn one prompt")
        ask(
            client,
            "turn two prompt",
            chat_id=first_turn.chat_id,
            parent_id=first_turn.assistant_message_id,
        )

    # Recent window: 1 chat with 2 turns (4 messages, 70 tokens) out of 2 lifetime chats.
    recent = usage(person, days=30)
    assert recent.status_code == 200, recent.text
    recent_body = recent.json()
    recent_totals = recent_body["totals"]
    assert recent_totals["total_chats"] == 2
    assert recent_totals["models_used"] == 2
    assert recent_totals["period_chats"] == 1, (
        f"expected 1 chat in the 30-day window, got {recent_totals['period_chats']}"
    )
    assert (
        recent_totals["messages"],
        recent_totals["user_messages"],
        recent_totals["assistant_messages"],
    ) == (4, 2, 2)
    assert (
        recent_totals["input_tokens"],
        recent_totals["output_tokens"],
        recent_totals["lifetime_tokens"],
    ) == (125, 95, 220)
    assert recent_body["first_message_at"] == old_ts, (
        f"expected lifetime first_message_at {old_ts}, got {recent_body['first_message_at']}"
    )
    assert sum(day["tokens"] for day in recent_body["heatmap"]) == 70
    assert sum(day["messages"] for day in recent_body["heatmap"]) == 4
    assert recent_body["top_models"] == [
        {
            "model_id": MOCK_MODEL_ID,
            "messages": 2,
            "input_tokens": 25,
            "output_tokens": 45,
            "total_tokens": 70,
        }
    ]
    assert recent_body["insights"]["most_used_model"] == MOCK_MODEL_ID
    assert recent_body["insights"]["average_tokens_per_chat"] == 110.0
    assert (
        recent_body["insights"]["user_message_share"],
        recent_body["insights"]["assistant_message_share"],
    ) == (50.0, 50.0)
    assert recent_body["insights"]["average_messages_per_active_day"] == round(
        4 / recent_totals["active_days"], 1
    )

    # Historical export range: only the older chat falls in this window.
    hist_start, hist_end = old_ts - 86400, old_ts + 86400
    historical = usage(person, start_date=hist_start, end_date=hist_end)
    assert historical.status_code == 200, historical.text
    hist_body = historical.json()
    assert hist_body["period"] == {"start_date": hist_start, "end_date": hist_end, "days": 3}
    assert hist_body["totals"]["total_chats"] == 2
    assert hist_body["totals"]["period_chats"] == 1
    assert (
        hist_body["totals"]["messages"],
        hist_body["totals"]["user_messages"],
        hist_body["totals"]["assistant_messages"],
        hist_body["totals"]["active_days"],
    ) == (2, 1, 1, 1)
    assert sum(day["tokens"] for day in hist_body["heatmap"]) == 150
    assert sum(day["chats"] for day in hist_body["heatmap"]) == 1
    hist_days = [day for day in hist_body["heatmap"] if day["messages"] > 0]
    assert len(hist_days) == 1 and hist_days[0]["models"] == {historical_model: 1}
    assert hist_body["top_models"] == [
        {
            "model_id": historical_model,
            "messages": 1,
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }
    ]
    assert hist_body["insights"]["most_used_model"] == historical_model
    assert hist_body["first_message_at"] == old_ts

    # Full default window ranks top_models by assistant message count across both periods.
    full_body = usage(person).json()
    assert full_body["totals"]["period_chats"] == 2
    assert [entry["model_id"] for entry in full_body["top_models"]] == [
        MOCK_MODEL_ID,
        historical_model,
    ]

    # Empty gap window: period counts drop to zero while lifetime totals and first_message_at stay.
    gap_start, gap_end = old_ts + 10 * 86400, old_ts + 20 * 86400
    gap = usage(person, start_date=gap_start, end_date=gap_end)
    assert gap.status_code == 200, gap.text
    gap_body = gap.json()
    assert gap_body["totals"]["total_chats"] == 2
    assert gap_body["totals"]["period_chats"] == 0
    assert (
        gap_body["totals"]["messages"],
        gap_body["totals"]["active_days"],
        gap_body["totals"]["peak_daily_tokens"],
    ) == (0, 0, 0)
    assert gap_body["top_models"] == []
    assert gap_body["insights"]["most_used_model"] is None
    assert gap_body["first_message_at"] == old_ts

    # Confirm isolation in the reverse direction: the other user sees only their own first message.
    other_body = usage(other).json()
    assert other_body["first_message_at"] == other_old_ts
    assert other_body["totals"]["lifetime_tokens"] == 800

    with httpx.Client(base_url=instance.base_url, timeout=30.0) as anon:
        assert anon.get("/api/v1/users/usage").status_code in (401, 403)
    assert usage(make_user(role="pending")).status_code == 401


@pytest.mark.parametrize(
    ("params", "status"),
    [({"days": 3}, 422), ({"start_date": 2_000_000_000, "end_date": 1_000_000_000}, 400)],
    ids=["period-too-short", "start-after-end"],
)
def test_usage_refuses_a_period_it_cannot_cover(make_user, params, status):
    assert usage(make_user(), **params).status_code == status


def test_chat_statistics_list_only_the_callers_chats(make_user, upstream):
    person, other = make_user(), make_user()
    upstream.queue(
        reply.text("an answer", match=reply.answering("a question")),
        reply.text("another answer", match=reply.answering("another question")),
    )
    with person.client() as client:
        turn, _ = ask(client, "a question")
    with other.client() as client:
        others_turn, _ = ask(client, "another question")

    with person.client() as client:
        listed = client.get("/api/v1/chats/stats/usage")

    assert listed.status_code == 200, listed.text
    [stats] = listed.json()["items"]
    assert stats["id"] == turn.chat_id
    assert (stats["message_count"], stats["history_user_message_count"]) == (2, 1)
    assert stats["models"] == {MOCK_MODEL_ID: 1}
    assert others_turn.chat_id not in json.dumps(listed.json())


@pytest.mark.regression
def test_password_change_form_switch_round_trips_to_app_config(admin, make_user, preserve):
    """Regression test for #36943 (fb2276baeb)."""
    preserve("admin_config")
    person = make_user()

    with person.client() as user_client:
        refused = user_client.post(ADMIN_CONFIG, json={"ENABLE_PASSWORD_CHANGE_FORM": False})
    assert refused.status_code in (401, 403), (
        f"a non-admin could update admin config: {refused.status_code} {refused.text}"
    )

    with admin.client() as admin_client, person.client() as user_client:
        current = admin_client.get(ADMIN_CONFIG).json()
        assert current["ENABLE_PASSWORD_CHANGE_FORM"] is True, current
        assert (
            user_client.get("/api/config").json()["features"]["enable_password_change_form"] is True
        )

        disabled = admin_client.post(
            ADMIN_CONFIG, json={**current, "ENABLE_PASSWORD_CHANGE_FORM": False}
        )
        assert disabled.status_code == 200, disabled.text
        assert admin_client.get(ADMIN_CONFIG).json()["ENABLE_PASSWORD_CHANGE_FORM"] is False
        assert (
            user_client.get("/api/config").json()["features"]["enable_password_change_form"]
            is False
        )

        # omitting the switch preserves the stored value instead of resetting it to True
        stored = admin_client.get(ADMIN_CONFIG).json()
        kept = admin_client.post(
            ADMIN_CONFIG,
            json={k: v for k, v in stored.items() if k != "ENABLE_PASSWORD_CHANGE_FORM"},
        )
        assert kept.status_code == 200, kept.text
        assert admin_client.get(ADMIN_CONFIG).json()["ENABLE_PASSWORD_CHANGE_FORM"] is False
        assert (
            user_client.get("/api/config").json()["features"]["enable_password_change_form"]
            is False
        )

        reenabled = admin_client.post(
            ADMIN_CONFIG, json={**stored, "ENABLE_PASSWORD_CHANGE_FORM": True}
        )
        assert reenabled.status_code == 200, reenabled.text
        assert admin_client.get(ADMIN_CONFIG).json()["ENABLE_PASSWORD_CHANGE_FORM"] is True
        assert (
            user_client.get("/api/config").json()["features"]["enable_password_change_form"] is True
        )
