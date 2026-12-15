"""Journey: the webhooks Open WebUI calls out to, a user's notification targets and the admin's.

A user's notification targets exist only while the admin has user webhooks switched on (off,
the routes answer 404 as if absent) and only for a user holding `features.webhooks`. A target's
test button delivers the test payload to the target's URL. The fetch guard refuses a target on
a loopback address, which is where the local listener lives, so delivery runs on an instance
booted with local fetching allowed, as the web loader tests do.

The admin's event webhooks are admin-only on every route. One subscribed to `user.created`
receives the event when the admin adds an account, with the event's envelope: its name, the
actor, the new account as subject and its role. Since 0.13.1 (3a4e4fdb4, titled `refac`) one
subscribed to `model.available` and `model.unavailable` receives each once when a model appears
in or drops out of the fetched model list, naming the model; a fetch that finds the same list
announces nothing. Adding a connection of 300 models and narrowing it to one announces every
one of them, and the server keeps only a few files open on its SQLite database afterwards; on
dev each announcement took a database connection of its own at once, so two such saves left
over 1000 open files and, at the default limit of 1024, every later request failed until a
restart (open-webui/open-webui#35638, stays red until that is fixed).

Dev 1c59e41e5 (titled `refac`) renamed fourteen events (`auth.signup` became `auth.signed_up`,
and so on). An event webhook an admin saved under the old names, as 0.13.5 stores it, keeps
working after the upgrade: the admin list shows it under the new names, a signup is delivered to
it as `auth.signed_up`, and adding another webhook keeps it. On dev the old name makes the whole
webhook invalid, so it is missing from the list, never called and dropped by the next save.

The page sends the user's timezone on every load. One subscribed to `user.updated` receives the
event once when the timezone changes and nothing when a load sends the timezone already stored;
on dev every load announces a user update, so that test stays red until
open-webui/open-webui#34837 is fixed (PR #34838).

A target subscribed to `chat.finished` is called when a reply finishes: an `away` one only once
the user has not been active for three minutes (every request with the user's token counts as
activity, so the test sets the stored time back while a slow reply streams), an `always` one at
once, one not subscribed to the event never. A target subscribed to `chat.failed` is called when
a reply fails, as the notifications docs promise; on dev a provider error that ends a reply
announces nothing, so that test stays red until the failure is published
(open-webui/open-webui#32003, fixed by 0a5095409).

A target subscribed to `channel.message` is called for every message in a channel whose access
list names its user. Once the user mutes the channel it is called only for a message that
@mentions them. A member of a group channel or a direct message is never called, since only the
access list is asked who may read and those channels keep their members apart from it; that test
stays red until open-webui/open-webui#32403 is fixed.

Discriminates: in a backend copy, `_check_notifications_access` skipping the switch turns the
switched-off test red (HTTP 200) and skipping the permission turns the permission test red,
`_normalize_target` skipping `validate_url` turns the loopback test red (the target is saved),
`test_target` sending an empty payload turns the delivery test red, `add_user` publishing
`user.updated` in place of `user.created` turns the event delivery test red, `get_all_models` no
longer publishing the availability events turns the model test red, the many-models test
fails on dev f1bcf9369 (1035 open files on the database) and passes with the event
delivery's database reads capped,
`dispatch_notification_event` skipping every `away` target turns the idle-user test red (nothing
is called) and ignoring a target's events turns the unsubscribed test red (the other target is
called); publishing `chat.failed` where a chat ends in an error turns the failed-reply test green.
On dev b704d0613, `send_notification` ignoring the mute turns the muted channel test red (the
ordinary message is delivered) and ignoring the mention turns it red as well (nothing is
delivered). The unchanged timezone test fails on dev 8e548c0f7 (four user updates for two
changes) and passes with PR #34838. The group and direct message
test fails on dev ad5c2f87e and passes in a backend copy whose `send_notification` also takes
the members of those channels as recipients.

An archived account's targets are called for nothing (#36243, fixed by #36256): neither for a
channel message that @mentions them nor for their calendar reminder, while an active account's
targets are. Both tests fail on dev 812bb3864 (the archived account's target is called) and pass
with 055b028a1.

Microsoft Teams Workflows URLs (`environment.api.powerplatform.com` and `logic.azure.com`)
receive an Adaptive Card alongside the raw event JSON, while classic Teams connector URLs
(`webhook.office.com`) keep the legacy MessageCard format (#28889, fixed by af8c3b8c0, #36192).
That test passes on dev 5168c0b61 and fails with af8c3b8c0 reverted (Workflows URLs receive only
raw event JSON without an Adaptive Card).
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.backends import write_rows
from harness.calendar_api import MINUTE_NS, create_event, default_calendar_id, set_timezone
from harness.channel_quotes import enable_channels, post_message
from harness.chat import send_message, wait_for_reply
from harness.inflight import start_slow_reply
from harness.listener import json_answer
from harness.second_provider import OPENAI_CONFIG, attach
from harness.web_retrieval import LOCAL_WEB_FETCH

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
PERMISSIONS = "/api/v1/users/default/permissions"
TARGETS = "/api/v1/notifications/targets"
EVENT_WEBHOOKS = "/api/events/webhooks"
CONFIG_IMPORT = "/api/v1/configs/import"
CONFIG_EXPORT = "/api/v1/configs/export"
REFUSED = {401, 403}


def _wait_for(condition, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def _save(client, path: str, **changes) -> None:
    current = client.get(path)
    current.raise_for_status()
    saved = client.post(path, json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def _allow_user_webhooks(client, switched_on: bool = True, permitted: bool = True) -> None:
    _save(client, ADMIN_CONFIG, ENABLE_USER_WEBHOOKS=switched_on)
    features = client.get(PERMISSIONS).json()["features"]
    _save(client, PERMISSIONS, features={**features, "webhooks": permitted})


@pytest.fixture(scope="module")
def fetching_instance(instance_with):
    return instance_with(LOCAL_WEB_FETCH)


@pytest.fixture
def user_webhooks(admin, preserve):
    """`user_webhooks(switched_on, permitted)` sets user webhooks on the shared instance."""
    preserve("admin_config", "permissions")

    def configure(switched_on: bool = True, permitted: bool = True) -> None:
        with admin.client() as client:
            _allow_user_webhooks(client, switched_on, permitted)

    return configure


# a user's notification targets


@pytest.mark.parametrize("role", ["user", "admin"])
def test_switched_off_user_webhooks_answer_404(user_webhooks, make_user, role):
    user_webhooks(switched_on=False)

    with make_user(role=role).client() as client:
        listed = client.get(TARGETS)

    assert listed.status_code == 404, listed.text


def test_a_user_without_webhooks_is_refused_and_an_admin_is_not(user_webhooks, make_user):
    user_webhooks(permitted=False)

    with make_user().client() as client:
        refused = client.get(TARGETS)
    with make_user(role="admin").client() as client:
        listed = client.get(TARGETS)

    assert refused.status_code == 403, refused.text
    assert listed.status_code == 200 and listed.json() == {"targets": []}, listed.text


def test_a_target_on_a_loopback_address_is_refused(user_webhooks, listener, make_user):
    user_webhooks()

    with make_user().client() as client:
        created = client.post(TARGETS, json={"config": {"url": f"{listener.base_url}/hook"}})
        listed = client.get(TARGETS)

    assert created.status_code == 400, created.text
    assert listed.json() == {"targets": []}
    assert listener.received == []


def test_the_test_button_delivers_the_test_payload(fetching_instance, preserve, listener):
    preserve("admin_config", "permissions", on=fetching_instance)
    with admin_of(fetching_instance).client() as client:
        _allow_user_webhooks(client)
    listener.route("POST", "/hook", json_answer({}))
    account = create_user(fetching_instance)

    with account.client() as client:
        created = client.post(
            TARGETS, json={"id": "ops", "config": {"url": f"{listener.base_url}/hook"}}
        )
        assert created.status_code == 200, created.text
        tested = client.post(f"{TARGETS}/ops/test")

    assert created.json()["is_default"] is True
    assert "url" not in created.json()["config"], "the target's URL was handed back unmasked"
    assert tested.status_code == 200 and tested.json() == {"ok": True}, tested.text
    [delivered] = listener.requests_to("/hook")
    assert delivered.json() == {"action": "test", "user_id": account.id}


# the admin's event webhooks


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", EVENT_WEBHOOKS),
        ("POST", EVENT_WEBHOOKS),
        ("PUT", f"{EVENT_WEBHOOKS}/any"),
        ("DELETE", f"{EVENT_WEBHOOKS}/any"),
    ],
)
def test_a_user_is_refused_every_event_webhook_route(make_user, method, path):
    with make_user().client() as client:
        refused = client.request(method, path, json={"url": "https://example.com/hook"})

    assert refused.status_code in REFUSED, refused.text


def test_an_admin_creates_updates_and_deletes_an_event_webhook(fetching_instance, listener):
    with admin_of(fetching_instance).client() as client:
        created = client.post(
            EVENT_WEBHOOKS,
            json={"name": "Audit", "url": f"{listener.base_url}/events", "events": ["user.*"]},
        )
        assert created.status_code == 200, created.text
        webhook_id = created.json()["id"]
        updated = client.put(f"{EVENT_WEBHOOKS}/{webhook_id}", json={"enabled": False})
        listed = client.get(EVENT_WEBHOOKS).json()
        deleted = client.delete(f"{EVENT_WEBHOOKS}/{webhook_id}")
        remaining = client.get(EVENT_WEBHOOKS).json()

    assert updated.status_code == 200, updated.text
    [stored] = [webhook for webhook in listed if webhook["id"] == webhook_id]
    assert (stored["name"], stored["events"], stored["enabled"]) == ("Audit", ["user.*"], False)
    assert deleted.status_code == 200, deleted.text
    assert webhook_id not in [webhook["id"] for webhook in remaining]


def test_a_new_account_is_delivered_to_an_event_webhook(fetching_instance, listener):
    listener.route("POST", "/events", json_answer({}))
    admin = admin_of(fetching_instance)
    with admin.client() as client:
        created = client.post(
            EVENT_WEBHOOKS,
            json={"url": f"{listener.base_url}/events", "events": ["user.created"]},
        )
        assert created.status_code == 200, created.text
        try:
            account = create_user(fetching_instance)
            assert _wait_for(lambda: listener.requests_to("/events")), "no event was delivered"
        finally:
            client.delete(f"{EVENT_WEBHOOKS}/{created.json()['id']}")

    [delivered] = listener.requests_to("/events")
    event = delivered.json()
    assert (event["event"], event["resource"], event["operation"]) == (
        "user.created",
        "user",
        "created",
    )
    assert event["subject"] == {"type": "user", "id": account.id}
    assert event["actor"]["id"] == admin.id and event["actor"]["role"] == "admin"
    assert event["source"] == "admin"
    assert event["data"] == {"role": "user"}


def _user_updates(listener, account_id: str) -> list[dict]:
    events = [request.json() for request in listener.requests_to("/events")]
    return [event for event in events if event["subject"].get("id") == account_id]


def test_a_page_load_in_the_same_timezone_is_not_delivered_as_a_user_update(
    fetching_instance, listener
):
    listener.route("POST", "/events", json_answer({}))
    account = create_user(fetching_instance)
    with admin_of(fetching_instance).client() as client:
        created = client.post(
            EVENT_WEBHOOKS,
            json={"url": f"{listener.base_url}/events", "events": ["user.updated"]},
        )
        assert created.status_code == 200, created.text
        try:
            with account.client() as account_client:
                # what three page loads in Berlin and then one in Tokyo send
                for timezone in ("Europe/Berlin", "Europe/Berlin", "Europe/Berlin", "Asia/Tokyo"):
                    set_timezone(account_client, timezone)
            assert _wait_for(lambda: len(_user_updates(listener, account.id)) >= 2), (
                f"the two timezone changes were not both delivered: "
                f"{_user_updates(listener, account.id)}"
            )
            # a bounded wait for any update the unchanged loads would add
            time.sleep(1)
        finally:
            client.delete(f"{EVENT_WEBHOOKS}/{created.json()['id']}")

    updates = _user_updates(listener, account.id)
    assert len(updates) == 2, (
        f"expected one user update per timezone change (2), got {len(updates)} for 4 page loads"
    )
    for event in updates:
        assert event["event"] == "user.updated", event
        assert event["data"] == {"updated_fields": ["timezone"]}, event


def _model_events(listener, model_id: str) -> list[dict]:
    events = [request.json() for request in listener.requests_to("/events")]
    return [event for event in events if event["subject"].get("id") == model_id]


def test_a_model_appearing_and_disappearing_is_delivered_to_an_event_webhook(
    fetching_instance, listener, preserve
):
    preserve(OPENAI_CONFIG, on=fetching_instance)
    listener.route("POST", "/events", json_answer({}))
    model_id = f"arrival-{uuid.uuid4().hex[:8]}"
    with admin_of(fetching_instance).client() as client:
        created = client.post(
            EVENT_WEBHOOKS,
            json={
                "url": f"{listener.base_url}/events",
                "events": ["model.available", "model.unavailable"],
            },
        )
        assert created.status_code == 200, created.text
        try:
            # the first fetch after boot only records the list, so it announces nothing
            client.get("/api/models", params={"refresh": True}).raise_for_status()
            attach(client, listener, model_id)
            assert _wait_for(lambda: _model_events(listener, model_id)), (
                f"no event announced the new model {model_id}"
            )
            client.get("/api/models", params={"refresh": True}).raise_for_status()
            listener.route("GET", "/v1/models", json_answer({"object": "list", "data": []}))
            client.get("/api/models", params={"refresh": True}).raise_for_status()
            assert _wait_for(lambda: len(_model_events(listener, model_id)) >= 2), (
                f"no event announced that {model_id} is gone"
            )
        finally:
            client.delete(f"{EVENT_WEBHOOKS}/{created.json()['id']}")

    events = _model_events(listener, model_id)
    assert [event["event"] for event in events] == ["model.available", "model.unavailable"], (
        f"expected the model to be announced once as available, then once as gone: {events}"
    )
    for event in events:
        assert event["subject"] == {"type": "model", "id": model_id}, event
        assert event["source"] == "system", event
        assert event["data"] == {"name": model_id}, event


RENAMED_EVENTS = {
    "auth.signup": "auth.signed_up",
    "auth.login": "auth.logged_in",
    "auth.logout": "auth.logged_out",
    "chat.finished": "chat.response_completed",
    "chat.failed": "chat.response_failed",
    "chat.deleted_all": "chat.all_deleted",
    "channel.message": "channel.message_posted",
    "file.deleted_all": "file.all_deleted",
    "function.enable_started": "function.enabling",
    "function.disable_started": "function.disabling",
    "calendar.alert": "calendar.alert_triggered",
    "feedback.deleted_all": "feedback.all_deleted",
    "notification.test": "notification.test_sent",
    "notification.manual": "notification.sent",
}


def _store_event_webhooks(client, webhooks: list[dict]) -> None:
    imported = client.post(CONFIG_IMPORT, json={"config": {"events.webhooks": webhooks}})
    assert imported.status_code == 200, imported.text


@pytest.mark.regression
def test_a_webhook_saved_under_renamed_events_keeps_working_after_the_upgrade(
    fetching_instance, preserve, listener
):
    preserve("admin_config", on=fetching_instance)
    listener.route("POST", "/renamed", json_answer({}))
    webhook_id = f"renamed-{uuid.uuid4().hex[:8]}"
    now = int(time.time())
    # the webhook as 0.13.5 saved it, under the event names of that release
    saved_before_upgrade = {
        "id": webhook_id,
        "name": "Signups",
        "url": f"{listener.base_url}/renamed",
        "enabled": True,
        "events": list(RENAMED_EVENTS),
        "targets": None,
        "created_at": now,
        "updated_at": now,
    }
    email = f"signup-{uuid.uuid4().hex[:8]}@example.com"
    with admin_of(fetching_instance).client() as client:
        _save(client, ADMIN_CONFIG, ENABLE_SIGNUP=True)
        stored = client.get(CONFIG_EXPORT).json().get("events.webhooks") or []
        _store_event_webhooks(client, [*stored, saved_before_upgrade])
        try:
            listed = client.get(EVENT_WEBHOOKS).json()
            shown = next((webhook for webhook in listed if webhook["id"] == webhook_id), None)
            assert shown is not None, "the webhook saved under the old event names is not listed"
            assert shown["events"] == list(RENAMED_EVENTS.values()), shown

            signed_up = httpx.post(
                f"{fetching_instance.base_url}/api/v1/auths/signup",
                json={"name": "New Person", "email": email, "password": "signup-password-1"},
                timeout=60.0,
            )
            assert signed_up.status_code == 200, signed_up.text
            assert _wait_for(lambda: len(listener.requests_to("/renamed")) >= 2), (
                "the signup was not delivered to the webhook saved under `auth.signup` and "
                f"`auth.login`: {[request.json() for request in listener.requests_to('/renamed')]}"
            )

            added = client.post(
                EVENT_WEBHOOKS,
                json={"url": f"{listener.base_url}/other", "events": ["user.created"]},
            )
            assert added.status_code == 200, added.text
            kept = [webhook["id"] for webhook in client.get(EVENT_WEBHOOKS).json()]
        finally:
            _store_event_webhooks(client, stored)

    assert webhook_id in kept, "adding another webhook dropped the one saved under the old names"
    events = {
        request.json()["event"]: request.json() for request in listener.requests_to("/renamed")
    }
    assert sorted(events) == ["auth.logged_in", "auth.signed_up"], events
    for event in events.values():
        assert event["subject"] == {"type": "user", "id": signed_up.json()["id"]}, event
    assert events["auth.signed_up"]["data"] == {"email": email}, events


# a finished reply and the user's targets


def _add_targets(account, *targets: dict) -> None:
    with account.client() as client:
        for target in targets:
            created = client.post(TARGETS, json=target)
            assert created.status_code == 200, created.text


def _mark_idle(instance, account) -> None:
    write_rows(
        instance, 'UPDATE "user" SET last_active_at = 0 WHERE id = :id', [{"id": account.id}]
    )


@pytest.fixture
def allowed_notifications(fetching_instance, preserve, listener):
    preserve("admin_config", "permissions", on=fetching_instance)
    with admin_of(fetching_instance).client() as client:
        _allow_user_webhooks(client)
    for path in ("/away", "/always", "/other", "/loud", "/muted"):
        listener.route("POST", path, json_answer({}))
    return fetching_instance


def test_an_away_target_is_called_once_the_user_has_been_idle(allowed_notifications, listener):
    account = create_user(allowed_notifications)
    _add_targets(
        account,
        {
            "id": "away",
            "config": {"url": f"{listener.base_url}/away"},
            "events": ["chat.finished"],
            "delivery": "away",
        },
    )

    with account.client() as client:
        start_slow_reply(client, allowed_notifications.upstream)
    _mark_idle(allowed_notifications, account)

    assert _wait_for(lambda: listener.requests_to("/away")), "the idle user's target was not called"
    body = listener.requests_to("/away")[0].json()
    assert body["action"] == "chat" and body["message"].startswith("part-0 ")


def test_a_target_not_subscribed_to_the_event_is_not_called(allowed_notifications, listener):
    account = create_user(allowed_notifications)
    _add_targets(
        account,
        {
            "id": "other",
            "config": {"url": f"{listener.base_url}/other"},
            "events": ["chat.failed"],
            "delivery": "always",
        },
        {
            "id": "always",
            "config": {"url": f"{listener.base_url}/always"},
            "events": ["chat.finished"],
            "delivery": "always",
        },
    )

    with account.client() as client:
        start_slow_reply(client, allowed_notifications.upstream, chunk_delay=0.01)

    assert _wait_for(lambda: listener.requests_to("/always")), (
        "the subscribed target was not called"
    )
    assert listener.requests_to("/other") == []


def test_a_reply_that_fails_calls_a_target_for_failed_chats(allowed_notifications, listener):
    account = create_user(allowed_notifications)
    _add_targets(
        account,
        {
            "id": "other",
            "config": {"url": f"{listener.base_url}/other"},
            "events": ["chat.failed"],
            "delivery": "always",
        },
    )
    allowed_notifications.upstream.queue(reply.error(500, "the provider is down"))

    with account.client() as client:
        turn = send_message(client, "say the codeword")
        failed = wait_for_reply(client, turn)

    assert "the provider is down" in str(failed.get("error"))
    assert _wait_for(lambda: listener.requests_to("/other")), (
        "the failed reply called nothing (open-webui/open-webui#32003)"
    )
    body = listener.requests_to("/other")[0].json()
    assert body["action"] == "chat_failed" and "the provider is down" in body["message"]


# a channel message and the members' targets


def _channel_target(url: str) -> dict:
    return {
        "id": "channel",
        "config": {"url": url},
        "events": ["channel.message"],
        "delivery": "always",
    }


def _shared_channel(admin, *readers) -> str:
    """A channel the admin shares with `readers`, each of whom has opened it once."""
    grants = [
        {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
        for reader in readers
    ]
    with admin.client() as client:
        created = client.post(
            "/api/v1/channels/create",
            json={"name": f"room-{uuid.uuid4().hex[:8]}", "access_grants": grants},
        )
    assert created.status_code == 200, created.text
    channel_id = created.json()["id"]
    for reader in readers:
        with reader.client() as client:
            assert client.get(f"/api/v1/channels/{channel_id}/messages").status_code == 200
    return channel_id


def test_a_muted_channel_calls_the_target_only_for_a_mention(allowed_notifications, listener):
    admin = admin_of(allowed_notifications)
    enable_channels(admin)
    loud, muted = create_user(allowed_notifications), create_user(allowed_notifications)
    _add_targets(loud, _channel_target(f"{listener.base_url}/loud"))
    _add_targets(muted, _channel_target(f"{listener.base_url}/muted"))
    channel_id = _shared_channel(admin, loud, muted)
    with muted.client() as client:
        saved = client.post(
            f"/api/v1/channels/{channel_id}/members/mute", json={"is_channel_muted": True}
        )
        assert saved.status_code == 200, saved.text

    post_message(admin, channel_id, "lunch is at noon")
    post_message(admin, channel_id, f"<@U:{muted.id}|{muted.name}> bring the keys")

    assert _wait_for(lambda: len(listener.requests_to("/loud")) == 2), (
        "the unmuted member's target did not get both messages"
    )
    assert _wait_for(lambda: listener.requests_to("/muted")), "the mention was not delivered"
    # a late delivery of the ordinary message would still be in flight
    time.sleep(1)
    delivered = [request.json()["message"] for request in listener.requests_to("/muted")]
    assert len(delivered) == 1 and "bring the keys" in delivered[0], delivered


@pytest.mark.regression
@pytest.mark.parametrize("kind", ["group", "dm"])
def test_a_member_of_a_group_or_direct_message_is_notified(allowed_notifications, listener, kind):
    admin = admin_of(allowed_notifications)
    enable_channels(admin)
    member = create_user(allowed_notifications)
    _add_targets(member, _channel_target(f"{listener.base_url}/{kind}"))
    with admin.client() as client:
        created = client.post(
            "/api/v1/channels/create",
            json={"name": f"{kind}-{uuid.uuid4().hex[:8]}", "type": kind, "user_ids": [member.id]},
        )
    assert created.status_code == 200, created.text
    channel_id = created.json()["id"]
    with member.client() as client:
        assert client.get(f"/api/v1/channels/{channel_id}/messages").status_code == 200

    post_message(admin, channel_id, "the boat leaves at six")

    assert _wait_for(lambda: listener.requests_to(f"/{kind}")), (
        f"a member of a {kind} channel got no notification (open-webui/open-webui#32403)"
    )
    assert "the boat leaves at six" in listener.requests_to(f"/{kind}")[0].json()["message"]


# an archived account's targets

# the scheduler polls every 10 s plus up to 2 s of jitter
SCHEDULER_POLL = 14.0


def _archive(instance, account) -> None:
    with admin_of(instance).client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == 200 and archived.json()["archived_at"], archived.text


def test_an_archived_member_is_not_notified_of_a_channel_message(allowed_notifications, listener):
    """Regression test for #36243, fixed by #36256."""
    admin = admin_of(allowed_notifications)
    enable_channels(admin)
    active, archived = create_user(allowed_notifications), create_user(allowed_notifications)
    for account, path in ((active, "/active-member"), (archived, "/archived-member")):
        listener.route("POST", path, json_answer({}))
        _add_targets(account, _channel_target(f"{listener.base_url}{path}"))
    channel_id = _shared_channel(admin, active, archived)
    _archive(allowed_notifications, archived)

    post_message(admin, channel_id, f"<@U:{archived.id}|{archived.name}> the gate code changed")

    assert _wait_for(lambda: listener.requests_to("/active-member")), (
        "the active member's target was not called"
    )
    # a late delivery to the archived member would still be in flight
    time.sleep(1)
    delivered = [request.json()["message"] for request in listener.requests_to("/archived-member")]
    assert delivered == [], f"the archived member's target was called with {delivered}"


def test_an_archived_users_calendar_reminder_is_not_sent(allowed_notifications, listener):
    """Regression test for #36243, fixed by #36256."""
    with admin_of(allowed_notifications).client() as client:
        _save(client, ADMIN_CONFIG, ENABLE_CALENDAR=True)
    active, archived = create_user(allowed_notifications), create_user(allowed_notifications)
    title = f"Dentist {uuid.uuid4().hex[:8]}"
    for account, path in ((active, "/active-reminder"), (archived, "/archived-reminder")):
        listener.route("POST", path, json_answer({}))
        _add_targets(
            account,
            {
                "id": "reminders",
                "config": {"url": f"{listener.base_url}{path}"},
                "events": ["calendar.alert_triggered"],
                "delivery": "always",
            },
        )
        with account.client() as client:
            set_timezone(client, "UTC")
            # the reminder is due at once and goes out on the scheduler's next poll
            created = create_event(
                client,
                default_calendar_id(client),
                title=title,
                start_at=time.time_ns() + 2 * MINUTE_NS,
                end_at=time.time_ns() + 32 * MINUTE_NS,
                meta={"alert_minutes": 2},
            )
        assert created.status_code == 200, created.text
    _archive(allowed_notifications, archived)

    assert _wait_for(lambda: listener.requests_to("/active-reminder"), 2 * SCHEDULER_POLL), (
        "the active user's reminder was never sent"
    )
    assert title in str(listener.requests_to("/active-reminder")[0].json())
    # a later delivery from the same poll would still be in flight
    time.sleep(2)
    delivered = [request.json() for request in listener.requests_to("/archived-reminder")]
    assert delivered == [], f"the archived user's reminder was sent: {delivered}"


# Microsoft Teams Workflows Adaptive Cards vs classic connector MessageCard


def _assert_adaptive_card(payload: dict, *, expected_event: str | None) -> None:
    assert payload.get("type") == "message", f"missing Adaptive Card envelope: {payload}"
    attachments = payload.get("attachments")
    assert isinstance(attachments, list) and len(attachments) == 1, payload
    attachment = attachments[0]
    assert attachment.get("contentType") == "application/vnd.microsoft.card.adaptive", attachment
    assert attachment.get("contentUrl") is None, attachment
    card = attachment.get("content") or {}
    assert card.get("$schema") == "http://adaptivecards.io/schemas/adaptive-card.json", card
    assert card.get("type") == "AdaptiveCard", card
    assert card.get("version") == "1.4", card
    blocks = card.get("body")
    assert isinstance(blocks, list) and len(blocks) >= 2, card
    assert all(
        block.get("type") == "TextBlock" and block.get("wrap") is True for block in blocks
    ), blocks
    assert blocks[0].get("weight") == "Bolder" and blocks[0].get("text"), blocks[0]
    assert blocks[-1].get("isSubtle") is True, blocks[-1]
    assert "(" in blocks[-1].get("text", "") and ")" in blocks[-1].get("text", ""), blocks[-1]

    texts = [block["text"] for block in blocks]
    if expected_event is not None:
        assert f"Event: {expected_event}" in texts, f"event line missing from card: {texts}"
        # title, description, event line, app name + version
        assert len(blocks) >= 4, f"expected title, description, event and footer blocks: {blocks}"
    else:
        assert not any(text.startswith("Event:") for text in texts), (
            f"unexpected Event line in card without event: {texts}"
        )


@pytest.mark.regression
def test_teams_workflows_webhooks_receive_adaptive_cards_and_classic_keeps_message_card(
    allowed_notifications, listener
):
    # #28889, #36192 (af8c3b8c0): Power Automate / Logic Apps get Adaptive Card + raw event JSON
    power_path = (
        "/default.environment.api.powerplatform.com/powerautomate/automations/direct/workflows/test"
    )
    logic_path = "/prod-01.westus.logic.azure.com/workflows/test/triggers/manual/paths/invoke"
    classic_path = "/example.webhook.office.com/webhookb2/legacy"
    target_path = "/default.environment.api.powerplatform.com/workflows/user-target"
    for path in (power_path, logic_path, classic_path, target_path):
        listener.route("POST", path, json_answer({}))

    admin = admin_of(allowed_notifications)
    created_ids: list[str] = []
    with admin.client() as client:
        try:
            for name, path in (
                ("Power Automate", power_path),
                ("Logic Apps", logic_path),
                ("Classic Teams", classic_path),
            ):
                created = client.post(
                    EVENT_WEBHOOKS,
                    json={
                        "name": name,
                        "url": f"{listener.base_url}{path}",
                        "events": ["user.created"],
                    },
                )
                assert created.status_code == 200, created.text
                created_ids.append(created.json()["id"])

            account = create_user(allowed_notifications)
            assert _wait_for(
                lambda: all(
                    listener.requests_to(path) for path in (power_path, logic_path, classic_path)
                )
            ), (
                "not every Teams webhook received the user.created event: "
                f"power={len(listener.requests_to(power_path))}, "
                f"logic={len(listener.requests_to(logic_path))}, "
                f"classic={len(listener.requests_to(classic_path))}"
            )
        finally:
            for webhook_id in created_ids:
                client.delete(f"{EVENT_WEBHOOKS}/{webhook_id}")

    [classic_delivered] = listener.requests_to(classic_path)
    classic = classic_delivered.json()
    assert classic.get("@type") == "MessageCard", classic
    assert classic.get("@context") == "http://schema.org/extensions", classic
    assert "attachments" not in classic, f"classic Teams URL received Adaptive Card: {classic}"
    sections = classic.get("sections") or []
    assert len(sections) == 1 and sections[0].get("activityTitle"), classic
    assert sections[0].get("text"), classic
    assert {"name": "event", "value": "user.created"} in sections[0].get("facts", []), classic

    for path in (power_path, logic_path):
        [delivered] = listener.requests_to(path)
        body = delivered.json()
        _assert_adaptive_card(body, expected_event="user.created")
        card_texts = [block["text"] for block in body["attachments"][0]["content"]["body"]]
        assert card_texts[0] == sections[0]["activityTitle"], card_texts
        assert sections[0]["text"] in card_texts, card_texts
        assert (body["event"], body["resource"], body["operation"]) == (
            "user.created",
            "user",
            "created",
        ), body
        assert body["subject"] == {"type": "user", "id": account.id}, body
        assert body["actor"]["id"] == admin.id, body
        assert body["data"] == {"role": "user"}, body

    # A notification target without an `event` key still gets an Adaptive Card plus raw fields
    with account.client() as client:
        created_target = client.post(
            TARGETS,
            json={"id": "teams", "config": {"url": f"{listener.base_url}{target_path}"}},
        )
        assert created_target.status_code == 200, created_target.text
        tested = client.post(f"{TARGETS}/teams/test")
    assert tested.status_code == 200 and tested.json() == {"ok": True}, tested.text
    [target_delivered] = listener.requests_to(target_path)
    target_body = target_delivered.json()
    _assert_adaptive_card(target_body, expected_event=None)
    assert target_body["action"] == "test" and target_body["user_id"] == account.id, target_body
