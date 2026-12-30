"""Journey: calendar sync across iCal subscriptions, .ics import/publishing and two-way CalDAV.

Covers the full user and admin lifecycle added in 0.14.0:
* Admin feature toggles (`ENABLE_CALENDAR_SUBSCRIPTIONS`, `ENABLE_CALENDAR_PUBLISHING`,
  `ENABLE_CALENDAR_CALDAV`) gate their routes and public feeds while leaving local calendars usable.
* Subscribing to an iCal feed imports regular, all-day, recurring (`RRULE`/`EXDATE`) and
  `VALARM` (`alert_minutes` / `alert_at`) events, skips cancelled ones, honours `ETag` /
  `If-None-Match` 304 no-ops, updates and removes events on refresh, enforces read-only access,
  hides the subscription URL from other users, blocks loopback/private targets without local web
  fetch and rejects oversized feeds.
* Importing an `.ics` file into a writable calendar creates and updates events in place without
  touching unrelated local events, and refuses read-only, unowned, server-backed, malformed and
  oversized uploads.
* Publishing a local calendar returns a secret token, serves unauthenticated `GET` and `HEAD`
  iCalendar feeds with `ETag` 304 support, rejects wrong tokens with 404, revokes immediately on
  unpublish or token rotation and hides the token and controls from non-owners (admins included).
* Two-way CalDAV discovers VEVENT collections via `PROPFIND`, connects without leaking passwords,
  pulls remote events, pushes local creates/updates/deletes with `PUT`/`DELETE` and persisted
  `href`/`etag` while preserving server-only properties and rejecting `412` conflicts, and updates
  rotated passwords via `/{id}/password`.

Discriminates: passes on dev c4588285f. In a scratch copy of `backend/`, making
`_check_calendar_feature` a no-op failed the toggle test (subscribe returned 200), returning `-1`
from `_alert_minutes` failed the subscription and `.ics` import tests, returning `False` from
`_is_subscription` failed the read-only subscription test (create returned 200), removing
`validate_url` and `max_bytes` from `fetch_ics` failed the IPv4/IPv6 SSRF tests (200) and the
oversized feed test (200), skipping `hmac.compare_digest` in `get_published_calendar` failed the
publishing test (wrong token returned 200), and returning `cal` unchanged from
`_hide_calendar_secrets` failed the CalDAV test (encrypted password leaked in connect response).

Once an admin archives a user (#36243, fixed by #36256), their published calendar answers 404 and
the scheduler stops refreshing their subscribed feed; restored, both work again. That test fails
on dev 812bb3864 (the published feed answers 200 and the feed is fetched again) and passes with
055b028a1.

When a CalDAV server lists an event with a foreign host or a path outside the connected calendar
(#37310, fixed by 6e55861e37), edits, moves and deletes stay pinned to the connected calendar's
own server and refuse outside paths with 422, and creating an event on a calendar URL without a
trailing slash writes inside that calendar. That test fails on 6e55861e37~1 (the foreign host
receives requests with credentials and outside paths are called).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import httpx
import pytest

from harness import backends
from harness.access import grant
from harness.actors import admin_of, create_user, sign_in
from harness.caldav_server import CALDAV_NS, DAV_NS, XML_NS, serve_caldav, vcalendar, vevent
from harness.calendar_api import (
    HOUR_NS,
    MINUTE_NS,
    NO_REMINDER,
    create_event,
    default_calendar_id,
    events_between,
    set_timezone,
    to_ns,
    to_utc,
    update_event,
)
from harness.listener import Listener, listening
from harness.web_retrieval import LOCAL_WEB_FETCH

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

MB = 1024 * 1024
LIMIT_MB = 1
SYNC_ENV = {**LOCAL_WEB_FETCH, "RAG_FILE_MAX_SIZE": str(LIMIT_MB)}

RANGE_START = to_ns(dt.datetime(2030, 6, 9, 0, 0, tzinfo=dt.timezone.utc))
RANGE_END = to_ns(dt.datetime(2030, 6, 20, 0, 0, tzinfo=dt.timezone.utc))


@pytest.fixture(scope="module")
def sync_instance(instance_with):
    """One instance with local web fetch on and a 1 MiB file size cap for sync journeys."""
    return instance_with(SYNC_ENV)


def _new_user_client(target_instance, timezone: str = "UTC"):
    actor = create_user(target_instance)
    client = actor.client()
    set_timezone(client, timezone)
    return actor, client


def _set_admin_flags(target_instance, **flags: bool) -> None:
    with target_instance.client() as client:
        current = client.get("/api/v1/auths/admin/config")
        assert current.status_code == 200, current.text
        updated = client.post("/api/v1/auths/admin/config", json={**current.json(), **flags})
        assert updated.status_code == 200, updated.text


def _serve_ics(listener: Listener, path: str, state: dict) -> str:
    """Serve mutable ICS content with ETag and If-None-Match 304 support."""

    def handler(request):
        if_none_match = next(
            (v for k, v in request.headers.items() if k.lower() == "if-none-match"), None
        )
        etag = state.get("etag")
        if etag and if_none_match == etag:
            return 304, {"ETag": etag}, b""
        headers = {"Content-Type": "text/calendar; charset=utf-8"}
        if etag:
            headers["ETag"] = etag
        return 200, headers, state["body"]

    listener.route("GET", path, handler)
    return f"{listener.base_url}{path}"


def _sample_ics(title: str = "Design Review", include_holiday: bool = True, extra: list[str] = ()):
    events = [
        vevent(
            "uid-regular@example.com",
            title,
            "20300610T100000Z",
            "20300610T110000Z",
            description="Q3 architecture deck",
            location="Room B",
            alarm_minutes=15,
        ),
        vevent(
            "uid-recurring@example.com",
            "Daily Standup",
            "20300610T090000Z",
            "20300610T093000Z",
            rrule="FREQ=DAILY;COUNT=4",
            exdate="20300612T090000Z",
        ),
        vevent(
            "uid-cancelled@example.com",
            "Cancelled Sync",
            "20300611T140000Z",
            "20300611T150000Z",
            status="CANCELLED",
        ),
    ]
    if include_holiday:
        events.append(
            vevent(
                "uid-allday@example.com",
                "Company Holiday",
                "20300612",
                "20300613",
                all_day=True,
            )
        )
    events.extend(extra)
    return vcalendar(events, name="Team Feed")


def _alert_at_by_id(target_instance, calendar_id: str) -> dict[str, int | None]:
    rows = backends.read_rows(
        target_instance,
        "SELECT id, alert_at FROM calendar_event WHERE calendar_id = :calendar_id",
        {"calendar_id": calendar_id},
    )
    return {row["id"]: row["alert_at"] for row in rows}


def _import_ics(client: httpx.Client, calendar_id: str, content: bytes) -> httpx.Response:
    return client.post(
        f"/api/v1/calendars/{calendar_id}/import",
        files={"file": ("calendar.ics", content, "text/calendar")},
    )


def _events_in_calendar(client: httpx.Client, calendar_id: str) -> list[dict]:
    return [
        event
        for event in events_between(client, RANGE_START, RANGE_END)
        if event["calendar_id"] == calendar_id
    ]


# ---------------------------------------------------------------- admin toggles


def test_admin_feature_toggles_gate_sync_routes_without_breaking_local_calendars(
    sync_instance, listener, preserve
):
    preserve("admin_config", on=sync_instance)
    _set_admin_flags(
        sync_instance,
        ENABLE_CALENDAR_SUBSCRIPTIONS=True,
        ENABLE_CALENDAR_PUBLISHING=True,
        ENABLE_CALENDAR_CALDAV=True,
    )

    feed_url = _serve_ics(listener, "/toggle-feed.ics", {"body": _sample_ics(), "etag": '"t1"'})
    caldav = serve_caldav(listener)
    caldav.put_remote(
        "work",
        "seed.ics",
        vcalendar(
            [vevent("seed@example.com", "Seed", "20300610T120000Z", "20300610T130000Z")],
            name="Work",
        ),
    )

    _owner, client = _new_user_client(sync_instance)
    try:
        local_id = default_calendar_id(client)
        subscribed = client.post("/api/v1/calendars/subscribe", json={"url": feed_url})
        assert subscribed.status_code == 200, subscribed.text
        sub_id = subscribed.json()["id"]

        published = client.post(f"/api/v1/calendars/{local_id}/publish")
        assert published.status_code == 200, published.text
        token = published.json()["data"]["publish"]["token"]

        connected = client.post(
            "/api/v1/calendars/caldav/connect",
            json={
                "url": caldav.base_url,
                "username": caldav.username,
                "password": caldav.password,
                "calendars": [{"url": caldav.calendar_url("work"), "name": "Work"}],
            },
        )
        assert connected.status_code == 200, connected.text
        caldav_id = connected.json()[0]["id"]

        # Disable subscriptions: subscribe and refresh are refused, local calendars stay usable.
        _set_admin_flags(sync_instance, ENABLE_CALENDAR_SUBSCRIPTIONS=False)
        features = client.get("/api/config").json()["features"]
        assert features["enable_calendar_subscriptions"] is False
        assert client.post("/api/v1/calendars/subscribe", json={"url": feed_url}).status_code == 403
        assert client.post(f"/api/v1/calendars/{sub_id}/refresh").status_code == 403
        local_event = create_event(
            client, local_id, title="Still Works", start_at=RANGE_START + HOUR_NS, meta=NO_REMINDER
        )
        assert local_event.status_code == 200, local_event.text

        # Disable publishing: creating a link is 403 and existing public feeds stop serving (404).
        _set_admin_flags(sync_instance, ENABLE_CALENDAR_PUBLISHING=False)
        features = client.get("/api/config").json()["features"]
        assert features["enable_calendar_publishing"] is False
        assert client.post(f"/api/v1/calendars/{local_id}/publish").status_code == 403
        public_feed = httpx.get(
            f"{sync_instance.base_url}/api/v1/calendars/{local_id}/publish/{token}.ics",
            timeout=30.0,
        )
        assert public_feed.status_code == 404, (
            "a published feed kept serving after publishing was turned off: "
            f"{public_feed.status_code}"
        )

        # Disable CalDAV: discover, connect, refresh, password and writes are refused.
        _set_admin_flags(sync_instance, ENABLE_CALENDAR_CALDAV=False)
        features = client.get("/api/config").json()["features"]
        assert features["enable_calendar_caldav"] is False
        assert (
            client.post(
                "/api/v1/calendars/caldav/discover",
                json={
                    "url": caldav.base_url,
                    "username": caldav.username,
                    "password": caldav.password,
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/calendars/caldav/connect",
                json={
                    "url": caldav.base_url,
                    "username": caldav.username,
                    "password": caldav.password,
                    "calendars": [{"url": caldav.calendar_url("work"), "name": "Work"}],
                },
            ).status_code
            == 403
        )
        assert client.post(f"/api/v1/calendars/{caldav_id}/refresh").status_code == 403
        assert (
            client.post(
                f"/api/v1/calendars/{caldav_id}/password", json={"password": "other"}
            ).status_code
            == 403
        )
        puts_before = len(caldav.requests_by_method("PUT"))
        caldav_write = create_event(
            client, caldav_id, title="Blocked", start_at=RANGE_START + HOUR_NS, meta=NO_REMINDER
        )
        assert caldav_write.status_code == 422, caldav_write.text
        assert len(caldav.requests_by_method("PUT")) == puts_before

        # Local calendar import and event deletion still work while all sync toggles are off.
        imported = _import_ics(
            client,
            local_id,
            vcalendar(
                [
                    vevent(
                        "local-imp@example.com", "Imported", "20300615T100000Z", "20300615T110000Z"
                    )
                ]
            ),
        )
        assert imported.status_code == 200, imported.text
        assert (
            client.delete(f"/api/v1/calendars/events/{local_event.json()['id']}/delete").status_code
            == 200
        )

        # Re-enabling publishing makes the existing published token serve again.
        _set_admin_flags(sync_instance, ENABLE_CALENDAR_PUBLISHING=True)
        restored = httpx.get(
            f"{sync_instance.base_url}/api/v1/calendars/{local_id}/publish/{token}.ics",
            timeout=30.0,
        )
        assert restored.status_code == 200, restored.text
    finally:
        client.close()


# ---------------------------------------------------------------- iCal subscriptions


def test_ical_subscription_syncs_event_types_refreshes_and_honours_etag_304(
    sync_instance, listener
):
    feed_state = {"body": _sample_ics(), "etag": '"feed-v1"'}
    feed_url = _serve_ics(listener, "/team.ics", feed_state)

    _owner, client = _new_user_client(sync_instance, timezone="UTC")
    try:
        subscribed = client.post("/api/v1/calendars/subscribe", json={"url": feed_url})
        assert subscribed.status_code == 200, subscribed.text
        cal = subscribed.json()
        sub_id = cal["id"]
        assert cal["name"] == "Team Feed"
        assert cal["data"]["source"]["etag"] == '"feed-v1"'
        assert cal["data"]["source"]["error"] is None

        listed = _events_in_calendar(client, sub_id)
        by_title: dict[str, list[dict]] = {}
        for event in listed:
            by_title.setdefault(event["title"], []).append(event)

        assert "Cancelled Sync" not in by_title, "cancelled VEVENT appeared in subscribed calendar"

        (regular,) = by_title["Design Review"]
        assert regular["description"] == "Q3 architecture deck"
        assert regular["location"] == "Room B"
        assert regular["all_day"] is False
        assert to_utc(regular["start_at"]) == dt.datetime(
            2030, 6, 10, 10, 0, tzinfo=dt.timezone.utc
        )
        assert to_utc(regular["end_at"]) == dt.datetime(2030, 6, 10, 11, 0, tzinfo=dt.timezone.utc)
        assert regular["meta"]["alert_minutes"] == 15

        (holiday,) = by_title["Company Holiday"]
        assert holiday["all_day"] is True
        assert to_utc(holiday["start_at"]) == dt.datetime(2030, 6, 12, 0, 0, tzinfo=dt.timezone.utc)
        assert to_utc(holiday["end_at"]) == dt.datetime(2030, 6, 12, 23, 59, tzinfo=dt.timezone.utc)
        assert holiday["meta"]["alert_minutes"] == -1

        alerts = _alert_at_by_id(sync_instance, sub_id)
        assert alerts[regular["id"]] == regular["start_at"] - 15 * MINUTE_NS, (
            f"VALARM alert_at was not computed from TRIGGER:-PT15M: {alerts[regular['id']]}"
        )
        assert alerts[holiday["id"]] is None, "event without VALARM should have no alert_at"

        standup_dates = [
            to_utc(ev["start_at"]).date().isoformat() for ev in by_title["Daily Standup"]
        ]
        assert standup_dates == ["2030-06-10", "2030-06-11", "2030-06-13"], (
            f"EXDATE 2030-06-12 was not excluded from expanded occurrences: {standup_dates}"
        )

        # Conditional refresh: If-None-Match matches -> 304 no-op keeps events intact.
        refreshed_304 = client.post(f"/api/v1/calendars/{sub_id}/refresh")
        assert refreshed_304.status_code == 200, refreshed_304.text
        assert refreshed_304.json()["data"]["source"]["error"] is None
        feed_requests = listener.requests_to("/team.ics")
        assert len(feed_requests) == 2
        if_none_match = next(
            (v for k, v in feed_requests[-1].headers.items() if k.lower() == "if-none-match"), None
        )
        assert if_none_match == '"feed-v1"', (
            f"refresh did not send If-None-Match: {if_none_match!r}"
        )
        assert {ev["title"] for ev in _events_in_calendar(client, sub_id)} == {
            "Design Review",
            "Company Holiday",
            "Daily Standup",
        }

        # Feed changes: update title, add one event, remove holiday -> refresh mirrors server.
        feed_state["etag"] = '"feed-v2"'
        feed_state["body"] = _sample_ics(
            title="Design Review v2",
            include_holiday=False,
            extra=[
                vevent(
                    "uid-retro@example.com", "Sprint Retro", "20300614T150000Z", "20300614T160000Z"
                )
            ],
        )
        refreshed_v2 = client.post(f"/api/v1/calendars/{sub_id}/refresh")
        assert refreshed_v2.status_code == 200, refreshed_v2.text
        assert refreshed_v2.json()["data"]["source"]["etag"] == '"feed-v2"'

        after = _events_in_calendar(client, sub_id)
        titles_after = {ev["title"] for ev in after}
        assert "Design Review v2" in titles_after
        assert "Sprint Retro" in titles_after
        assert "Company Holiday" not in titles_after, "deleted feed event stayed after refresh"
        updated_regular = next(ev for ev in after if ev["title"] == "Design Review v2")
        assert updated_regular["id"] == regular["id"], "updated feed event lost its stable id"
    finally:
        client.close()


def test_subscribed_calendar_is_read_only_and_hides_source_from_other_users(
    sync_instance, listener
):
    feed_url = _serve_ics(listener, "/readonly.ics", {"body": _sample_ics(), "etag": '"ro1"'})
    owner, owner_client = _new_user_client(sync_instance)
    reader, reader_client = _new_user_client(sync_instance)
    admin = admin_of(sync_instance)
    try:
        local_id = default_calendar_id(owner_client)
        subscribed = owner_client.post("/api/v1/calendars/subscribe", json={"url": feed_url})
        assert subscribed.status_code == 200, subscribed.text
        sub_id = subscribed.json()["id"]

        shared = owner_client.post(
            f"/api/v1/calendars/{sub_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
        assert shared.status_code == 200, shared.text

        synced_event = _events_in_calendar(owner_client, sub_id)[0]
        local_event = create_event(
            owner_client, local_id, title="Local", start_at=RANGE_START + HOUR_NS, meta=NO_REMINDER
        )
        assert local_event.status_code == 200, local_event.text

        # Owner and admin cannot create, edit, move into, delete, import into or set default.
        for actor_client in (owner_client, sync_instance.client()):
            try:
                assert (
                    create_event(
                        actor_client,
                        sub_id,
                        title="Injected",
                        start_at=RANGE_START + HOUR_NS,
                        meta=NO_REMINDER,
                    ).status_code
                    == 403
                )
                assert (
                    update_event(actor_client, synced_event["id"], title="Edited").status_code
                    == 403
                )
                assert (
                    actor_client.delete(
                        f"/api/v1/calendars/events/{synced_event['id']}/delete"
                    ).status_code
                    == 403
                )
            finally:
                if actor_client is not owner_client:
                    actor_client.close()

        assert (
            update_event(owner_client, local_event.json()["id"], calendar_id=sub_id).status_code
            == 403
        )
        assert owner_client.post(f"/api/v1/calendars/{sub_id}/default").status_code == 403
        assert _import_ics(owner_client, sub_id, _sample_ics()).status_code == 403
        assert owner_client.post(f"/api/v1/calendars/{sub_id}/publish").status_code == 400
        assert owner_client.post(f"/api/v1/calendars/{local_id}/refresh").status_code == 400

        # Non-owners cannot refresh and never see the subscription URL.
        assert reader_client.post(f"/api/v1/calendars/{sub_id}/refresh").status_code == 403
        with admin.client() as admin_client:
            assert admin_client.post(f"/api/v1/calendars/{sub_id}/refresh").status_code == 403

        listed_for_reader = reader_client.get("/api/v1/calendars/").json()
        reader_sub = next(c for c in listed_for_reader if c["id"] == sub_id)
        assert "url" not in (reader_sub.get("data") or {}).get("source", {}), (
            f"subscription URL leaked to shared reader: {reader_sub}"
        )
        fetched_for_reader = reader_client.get(f"/api/v1/calendars/{sub_id}").json()
        assert "url" not in (fetched_for_reader.get("data") or {}).get("source", {})
    finally:
        owner_client.close()
        reader_client.close()


# ---------------------------------------------------------------- SSRF & size caps


@pytest.mark.parametrize(
    ("host", "url_template"),
    [
        ("127.0.0.1", "http://127.0.0.1:{port}/ssrf.ics"),
        ("::1", "http://[::1]:{port}/ssrf.ics"),
        ("127.0.0.1", "http://169.254.169.254/latest/meta-data/"),
    ],
    ids=["ipv4-loopback", "ipv6-loopback", "metadata-ip"],
)
def test_calendar_sync_blocks_loopback_and_private_targets_without_local_fetch(
    instance, make_user, host, url_template
):
    with listening(host=host) as target_listener:
        target_listener.route(
            "GET", "/ssrf.ics", (200, {"Content-Type": "text/calendar"}, _sample_ics())
        )
        target = url_template.format(port=target_listener.port)
        with make_user().client() as client:
            sub = client.post("/api/v1/calendars/subscribe", json={"url": target})
            dav = client.post(
                "/api/v1/calendars/caldav/discover",
                json={"url": target, "username": "u", "password": "p"},
            )

        assert sub.status_code == 400, f"subscribe allowed non-global target {target}: {sub.text}"
        assert dav.status_code == 400, (
            f"caldav discover allowed non-global target {target}: {dav.text}"
        )
        assert target_listener.received == [], f"blocked target {target} reached the local listener"


def test_oversized_ics_feed_and_import_are_rejected(sync_instance, listener):
    oversized_body = (
        b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:big@example.com\r\n"
        b"DTSTART:20300610T100000Z\r\nSUMMARY:Big\r\nDESCRIPTION:"
        + b"a" * (LIMIT_MB * MB + 64 * 1024)
        + b"\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    big_url = _serve_ics(listener, "/huge.ics", {"body": oversized_body, "etag": '"huge"'})

    _owner, client = _new_user_client(sync_instance)
    try:
        local_id = default_calendar_id(client)
        before_ids = {c["id"] for c in client.get("/api/v1/calendars/").json()}

        sub = client.post("/api/v1/calendars/subscribe", json={"url": big_url})
        assert sub.status_code == 400, f"oversized subscription was accepted: {sub.text}"
        assert "size limit" in sub.text.lower()
        assert {c["id"] for c in client.get("/api/v1/calendars/").json()} == before_ids

        imported = _import_ics(client, local_id, oversized_body)
        assert imported.status_code == 413, (
            f"oversized import was not rejected with 413: {imported.text}"
        )
    finally:
        client.close()


# ---------------------------------------------------------------- .ics import


def test_ics_import_writes_and_updates_events_and_rejects_invalid_targets_or_files(sync_instance):
    owner, owner_client = _new_user_client(sync_instance, timezone="UTC")
    writer, writer_client = _new_user_client(sync_instance, timezone="UTC")
    reader, reader_client = _new_user_client(sync_instance, timezone="UTC")
    stranger, stranger_client = _new_user_client(sync_instance, timezone="UTC")
    try:
        created = owner_client.post(
            "/api/v1/calendars/create",
            json={
                "name": "Shared Import",
                "access_grants": [
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                    grant("user", reader.id, "read"),
                ],
            },
        )
        assert created.status_code == 200, created.text
        cal_id = created.json()["id"]

        unrelated = create_event(
            owner_client,
            cal_id,
            title="Hand-Made Event",
            start_at=to_ns(dt.datetime(2030, 6, 18, 12, 0, tzinfo=dt.timezone.utc)),
            meta=NO_REMINDER,
        )
        assert unrelated.status_code == 200, unrelated.text
        unrelated_id = unrelated.json()["id"]

        first_import = _import_ics(owner_client, cal_id, _sample_ics())
        assert first_import.status_code == 200, first_import.text
        assert first_import.json() == {"count": 3}

        listed = _events_in_calendar(owner_client, cal_id)
        regular_before = next(ev for ev in listed if ev["title"] == "Design Review")
        assert regular_before["meta"]["alert_minutes"] == 15

        # Re-importing updated ICS updates in place and keeps unrelated local events intact.
        second_import = _import_ics(
            writer_client, cal_id, _sample_ics(title="Design Review Updated")
        )
        assert second_import.status_code == 200, second_import.text
        listed_after = _events_in_calendar(owner_client, cal_id)
        updated = [ev for ev in listed_after if ev["title"] == "Design Review Updated"]
        assert len(updated) == 1 and updated[0]["id"] == regular_before["id"]
        assert any(ev["id"] == unrelated_id for ev in listed_after)

        # Read-only user and stranger cannot import; malformed file is refused cleanly.
        assert _import_ics(reader_client, cal_id, _sample_ics()).status_code == 403
        assert _import_ics(stranger_client, cal_id, _sample_ics()).status_code == 403
        bad = _import_ics(owner_client, cal_id, b"definitely not an icalendar file")
        assert bad.status_code == 400, bad.text
        assert any(ev["id"] == unrelated_id for ev in _events_in_calendar(owner_client, cal_id))
    finally:
        for c in (owner_client, writer_client, reader_client, stranger_client):
            c.close()


# ---------------------------------------------------------------- .ics publishing


def test_ics_publishing_serves_public_feed_handles_etag_revokes_and_protects_token(sync_instance):
    owner, owner_client = _new_user_client(sync_instance, timezone="UTC")
    writer, writer_client = _new_user_client(sync_instance, timezone="UTC")
    admin = admin_of(sync_instance)
    try:
        created = owner_client.post(
            "/api/v1/calendars/create",
            json={
                "name": "Public Roadmap",
                "access_grants": [
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                ],
            },
        )
        assert created.status_code == 200, created.text
        cal_id = created.json()["id"]

        assert (
            create_event(
                owner_client,
                cal_id,
                title="Launch Keynote",
                description="Main stage",
                location="Hall A",
                start_at=to_ns(dt.datetime(2030, 6, 10, 14, 0, tzinfo=dt.timezone.utc)),
                end_at=to_ns(dt.datetime(2030, 6, 10, 15, 0, tzinfo=dt.timezone.utc)),
                meta=NO_REMINDER,
            ).status_code
            == 200
        )
        assert (
            create_event(
                owner_client,
                cal_id,
                title="Release Day",
                start_at=to_ns(dt.datetime(2030, 6, 11, 0, 0, tzinfo=dt.timezone.utc)),
                end_at=to_ns(dt.datetime(2030, 6, 11, 23, 59, tzinfo=dt.timezone.utc)),
                all_day=True,
                meta=NO_REMINDER,
            ).status_code
            == 200
        )
        assert (
            create_event(
                owner_client,
                cal_id,
                title="Weekly Sync",
                start_at=to_ns(dt.datetime(2030, 6, 10, 9, 0, tzinfo=dt.timezone.utc)),
                end_at=to_ns(dt.datetime(2030, 6, 10, 9, 30, tzinfo=dt.timezone.utc)),
                rrule="RRULE:FREQ=WEEKLY;COUNT=3\nEXDATE:20300617T090000",
                meta=NO_REMINDER,
            ).status_code
            == 200
        )

        published = owner_client.post(f"/api/v1/calendars/{cal_id}/publish")
        assert published.status_code == 200, published.text
        token = published.json()["data"]["publish"]["token"]
        assert isinstance(token, str) and len(token) >= 20

        # Unauthenticated GET & HEAD serve valid text/calendar with ETag 304 support.
        # The tag changed every second until #36760 (fix #36761), so this was red now and then.
        feed_url = f"{sync_instance.base_url}/api/v1/calendars/{cal_id}/publish/{token}.ics"
        get_resp = httpx.get(feed_url, timeout=30.0)
        assert get_resp.status_code == 200, get_resp.text
        assert get_resp.headers["content-type"].startswith("text/calendar")
        assert get_resp.headers.get("cache-control") == "private, no-cache"
        etag = get_resp.headers.get("etag")
        assert etag
        body = get_resp.text
        assert "BEGIN:VCALENDAR" in body and "END:VCALENDAR" in body
        assert "X-WR-CALNAME:Public Roadmap" in body
        assert "SUMMARY:Launch Keynote" in body
        assert "SUMMARY:Release Day" in body
        assert "SUMMARY:Weekly Sync" in body
        assert "RRULE:FREQ=WEEKLY;COUNT=3" in body
        assert "EXDATE" in body

        not_modified = httpx.get(feed_url, headers={"If-None-Match": etag}, timeout=30.0)
        assert not_modified.status_code == 304
        assert not_modified.content == b""

        head_resp = httpx.head(feed_url, timeout=30.0)
        assert head_resp.status_code == 200
        assert head_resp.headers["content-type"].startswith("text/calendar")
        assert head_resp.headers.get("etag") == etag
        assert head_resp.content == b""

        wrong = httpx.get(
            f"{sync_instance.base_url}/api/v1/calendars/{cal_id}/publish/wrong-token.ics",
            timeout=30.0,
        )
        assert wrong.status_code == 404

        # Non-owners (shared writer and admin) cannot see the token or publish/unpublish.
        with admin.client() as admin_client:
            for other_client in (writer_client, admin_client):
                listed = other_client.get("/api/v1/calendars/").json()
                assert token not in json.dumps(listed), "publish token leaked in calendar list"
                fetched = other_client.get(f"/api/v1/calendars/{cal_id}").json()
                assert token not in json.dumps(fetched), (
                    "publish token leaked in get_calendar_by_id"
                )
                assert other_client.post(f"/api/v1/calendars/{cal_id}/publish").status_code == 403
                assert other_client.delete(f"/api/v1/calendars/{cal_id}/publish").status_code == 403

        # Re-publishing rotates the token and invalidates the old URL immediately.
        rotated = owner_client.post(f"/api/v1/calendars/{cal_id}/publish")
        assert rotated.status_code == 200, rotated.text
        new_token = rotated.json()["data"]["publish"]["token"]
        assert new_token != token
        assert httpx.get(feed_url, timeout=30.0).status_code == 404
        new_feed_url = f"{sync_instance.base_url}/api/v1/calendars/{cal_id}/publish/{new_token}.ics"
        assert httpx.get(new_feed_url, timeout=30.0).status_code == 200

        # Unpublishing revokes access immediately.
        unpublished = owner_client.delete(f"/api/v1/calendars/{cal_id}/publish")
        assert unpublished.status_code == 200, unpublished.text
        assert "publish" not in (unpublished.json().get("data") or {})
        assert httpx.get(new_feed_url, timeout=30.0).status_code == 404
    finally:
        owner_client.close()
        writer_client.close()


# ---------------------------------------------------------------- two-way CalDAV


def test_caldav_discover_connect_two_way_sync_conflict_and_password_rotation(
    sync_instance, listener
):
    caldav = serve_caldav(listener, username="alice", password="cal-secret-v1")
    initial_etag = caldav.put_remote(
        "work",
        "remote-1.ics",
        vcalendar(
            [
                vevent(
                    "remote-uid-1@example.com",
                    "Remote Kickoff",
                    "20300610T130000Z",
                    "20300610T140000Z",
                    description="From server",
                    alarm_minutes=20,
                    extra_lines=("X-EXTERNAL-TAG:keep-me",),
                )
            ],
            name="Work",
        ),
    )

    owner, owner_client = _new_user_client(sync_instance, timezone="UTC")
    reader, reader_client = _new_user_client(sync_instance, timezone="UTC")
    try:
        local_id = default_calendar_id(owner_client)

        # Bad credentials are rejected on discover.
        bad_auth = owner_client.post(
            "/api/v1/calendars/caldav/discover",
            json={"url": caldav.base_url, "username": "alice", "password": "wrong"},
        )
        assert bad_auth.status_code == 400, bad_auth.text

        # Valid discover follows principal -> home and returns only VEVENT collections.
        discovered = owner_client.post(
            "/api/v1/calendars/caldav/discover",
            json={"url": caldav.base_url, "username": "alice", "password": "cal-secret-v1"},
        )
        assert discovered.status_code == 200, discovered.text
        assert discovered.json() == [
            {
                "url": caldav.calendar_url("work"),
                "name": "Work",
                "color": "#0ea5e9",
                "connected": False,
            }
        ]

        # Connect pulls initial remote events and never leaks the password.
        connected = owner_client.post(
            "/api/v1/calendars/caldav/connect",
            json={
                "url": caldav.base_url,
                "username": "alice",
                "password": "cal-secret-v1",
                "calendars": [
                    {"url": caldav.calendar_url("work"), "name": "Work", "color": "#0ea5e9"}
                ],
            },
        )
        assert connected.status_code == 200, connected.text
        cal = connected.json()[0]
        caldav_id = cal["id"]
        assert "password" not in cal["data"]["source"]
        assert "cal-secret-v1" not in json.dumps(cal)

        listed_cals = owner_client.get("/api/v1/calendars/").json()
        assert "cal-secret-v1" not in json.dumps(listed_cals)
        owner_cal = next(c for c in listed_cals if c["id"] == caldav_id)
        assert "password" not in owner_cal["data"]["source"]
        assert owner_cal["data"]["source"]["error"] is None

        # Sharing hides url, username and password from non-owners.
        assert (
            owner_client.post(
                f"/api/v1/calendars/{caldav_id}/access/update",
                json={"access_grants": [grant("user", reader.id, "read")]},
            ).status_code
            == 200
        )
        reader_cal = reader_client.get(f"/api/v1/calendars/{caldav_id}").json()
        for secret_key in ("url", "username", "password"):
            assert secret_key not in reader_cal["data"]["source"]

        # Re-discover marks the connected calendar as connected=True.
        rediscovered = owner_client.post(
            "/api/v1/calendars/caldav/discover",
            json={"url": caldav.base_url, "username": "alice", "password": "cal-secret-v1"},
        )
        assert rediscovered.status_code == 200, rediscovered.text
        assert rediscovered.json()[0]["connected"] is True

        # Remote event was pulled with its href and etag persisted.
        pulled = _events_in_calendar(owner_client, caldav_id)
        assert len(pulled) == 1
        remote_event = pulled[0]
        assert remote_event["title"] == "Remote Kickoff"
        assert remote_event["data"]["href"] == f"{caldav.calendar_url('work')}remote-1.ics"
        assert remote_event["data"]["etag"] == initial_etag

        # Refresh when CTag is unchanged skips REPORT calls.
        reports_before = len(caldav.requests_by_method("REPORT"))
        noop_refresh = owner_client.post(f"/api/v1/calendars/{caldav_id}/refresh")
        assert noop_refresh.status_code == 200, noop_refresh.text
        assert len(caldav.requests_by_method("REPORT")) == reports_before

        # Local create pushes PUT with If-None-Match: * and persists remote href + etag.
        created_local = create_event(
            owner_client,
            caldav_id,
            title="Created Locally",
            description="Pushed to CalDAV",
            location="Office",
            start_at=to_ns(dt.datetime(2030, 6, 11, 10, 0, tzinfo=dt.timezone.utc)),
            end_at=to_ns(dt.datetime(2030, 6, 11, 11, 0, tzinfo=dt.timezone.utc)),
            meta=NO_REMINDER,
        )
        assert created_local.status_code == 200, created_local.text
        pushed = created_local.json()
        pushed_href = pushed["data"]["href"]
        pushed_etag = pushed["data"]["etag"]
        assert pushed_href.startswith(caldav.calendar_url("work"))
        assert pushed_etag
        pushed_filename = pushed_href.rsplit("/", 1)[-1]
        server_items = caldav.stored_items("work")
        assert pushed_filename in server_items
        assert server_items[pushed_filename].etag == pushed_etag
        assert b"SUMMARY:Created Locally" in server_items[pushed_filename].content

        # Local update reads from server, pushes PUT with If-Match and preserves X-EXTERNAL-TAG.
        edited = update_event(owner_client, remote_event["id"], title="Remote Kickoff Updated")
        assert edited.status_code == 200, edited.text
        new_etag = edited.json()["data"]["etag"]
        assert new_etag and new_etag != initial_etag
        updated_remote_ics = caldav.stored_items("work")["remote-1.ics"].content
        assert b"SUMMARY:Remote Kickoff Updated" in updated_remote_ics
        assert b"X-EXTERNAL-TAG:keep-me" in updated_remote_ics

        # Conflict: a server-side change bumps the remote ETag, so stale local update gets 422
        # and triggers a background refresh that brings the server's version back locally.
        caldav.put_remote(
            "work",
            "remote-1.ics",
            vcalendar(
                [
                    vevent(
                        "remote-uid-1@example.com",
                        "Changed On Server",
                        "20300610T130000Z",
                        "20300610T140000Z",
                    )
                ],
                name="Work",
            ),
        )
        conflict = update_event(owner_client, remote_event["id"], title="Stale Overwrite")
        assert conflict.status_code == 422, f"stale CalDAV edit was not refused: {conflict.text}"
        assert b"SUMMARY:Changed On Server" in caldav.stored_items("work")["remote-1.ics"].content
        assert backends.wait_until(
            lambda: (
                owner_client.get(f"/api/v1/calendars/events/{remote_event['id']}").json()["title"]
                == "Changed On Server"
            ),
            timeout=10.0,
        ), "conflict did not refresh the server's updated event"

        # Password rotation: refresh records error, non-owner and local calendars are refused,
        # and owner updating password clears the error and syncs new remote events.
        caldav.password = "cal-secret-v2"
        caldav.put_remote(
            "work",
            "after-rotation.ics",
            vcalendar(
                [
                    vevent(
                        "rot-uid@example.com",
                        "After Rotation",
                        "20300616T100000Z",
                        "20300616T110000Z",
                    )
                ],
                name="Work",
            ),
        )
        failed_refresh = owner_client.post(f"/api/v1/calendars/{caldav_id}/refresh")
        assert failed_refresh.status_code == 200, failed_refresh.text
        assert failed_refresh.json()["data"]["source"]["error"]

        assert (
            reader_client.post(
                f"/api/v1/calendars/{caldav_id}/password", json={"password": "cal-secret-v2"}
            ).status_code
            == 403
        )
        assert (
            owner_client.post(
                f"/api/v1/calendars/{local_id}/password", json={"password": "cal-secret-v2"}
            ).status_code
            == 400
        )

        rotated = owner_client.post(
            f"/api/v1/calendars/{caldav_id}/password", json={"password": "cal-secret-v2"}
        )
        assert rotated.status_code == 200, rotated.text
        assert rotated.json()["data"]["source"]["error"] is None
        assert "cal-secret-v2" not in json.dumps(rotated.json())
        assert "cal-secret-v2" not in json.dumps(owner_client.get("/api/v1/calendars/").json())
        titles_after_rotation = {ev["title"] for ev in _events_in_calendar(owner_client, caldav_id)}
        assert "After Rotation" in titles_after_rotation

        # Local delete pushes DELETE with If-Match using the rotated password.
        deleted = owner_client.delete(f"/api/v1/calendars/events/{pushed['id']}/delete")
        assert deleted.status_code == 200, deleted.text
        assert pushed_filename not in caldav.stored_items("work")
        assert owner_client.get(f"/api/v1/calendars/events/{pushed['id']}").status_code == 404

        # CalDAV calendars cannot be imported into or published.
        assert _import_ics(owner_client, caldav_id, _sample_ics()).status_code == 400
        assert owner_client.post(f"/api/v1/calendars/{caldav_id}/publish").status_code == 400
    finally:
        owner_client.close()
        reader_client.close()


def _caldav_multistatus(entries: list[tuple[str, str]]) -> tuple[int, dict[str, str], bytes]:
    responses = "".join(
        f"<d:response><d:href>{escape(href)}</d:href>"
        f"<d:propstat><d:prop>{props}</d:prop>"
        f"<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
        for href, props in entries
    )
    body = (
        f'<?xml version="1.0" encoding="utf-8"?><d:multistatus {XML_NS}>{responses}</d:multistatus>'
    ).encode("utf-8")
    return 207, {"Content-Type": "application/xml; charset=utf-8"}, body


def test_caldav_writes_pin_event_urls_to_the_connected_calendar(sync_instance):
    """Regression test for #37310 (6e55861e37): CalDAV writes stay pinned to the calendar."""
    with listening() as caldav_listener, listening() as bystander:
        caldav = serve_caldav(caldav_listener, username="alice", password="cal-secret-v1")

        # Seed two valid items on the connected CalDAV server whose REPORT hrefs point at bystander.
        foreign_edit_ics = vcalendar(
            [
                vevent(
                    "foreign-edit@example.com",
                    "Foreign Host Edit",
                    "20300610T100000Z",
                    "20300610T110000Z",
                )
            ],
            name="Work",
        )
        foreign_del_ics = vcalendar(
            [
                vevent(
                    "foreign-del@example.com",
                    "Foreign Host Delete",
                    "20300611T100000Z",
                    "20300611T110000Z",
                )
            ],
            name="Work",
        )
        outside_path_ics = vcalendar(
            [
                vevent(
                    "outside-path@example.com",
                    "Outside Path Event",
                    "20300612T100000Z",
                    "20300612T110000Z",
                )
            ],
            name="Work",
        )
        prefix_sibling_ics = vcalendar(
            [
                vevent(
                    "prefix-sibling@example.com",
                    "Prefix Sibling Event",
                    "20300613T100000Z",
                    "20300613T110000Z",
                )
            ],
            name="Work",
        )
        dotdot_ics = vcalendar(
            [
                vevent(
                    "dotdot@example.com",
                    "DotDot Traversal Event",
                    "20300614T100000Z",
                    "20300614T110000Z",
                )
            ],
            name="Work",
        )

        foreign_edit_etag = caldav.put_remote("work", "foreign-edit.ics", foreign_edit_ics)
        foreign_del_etag = caldav.put_remote("work", "foreign-del.ics", foreign_del_ics)

        advertised = [
            (
                f"{bystander.base_url}/calendars/work/foreign-edit.ics",
                foreign_edit_etag,
                foreign_edit_ics,
            ),
            (
                f"{bystander.base_url}/calendars/work/foreign-del.ics",
                foreign_del_etag,
                foreign_del_ics,
            ),
            ("/other/outside-path.ics", '"out-1"', outside_path_ics),
            ("/calendars/work-other/prefix-sibling.ics", '"out-2"', prefix_sibling_ics),
            ("/calendars/work/%2e%2e/other/dotdot.ics", '"out-3"', dotdot_ics),
        ]
        by_path = {urlsplit(href).path: (href, etag, body) for href, etag, body in advertised}

        # Answer GET/PUT/DELETE on bystander and outside paths so pre-fix bugs succeed visibly.
        for method, answer in (
            ("GET", (200, {"Content-Type": "text/calendar", "ETag": '"b1"'}, foreign_edit_ics)),
            ("PUT", (204, {"ETag": '"b2"'}, b"")),
            ("DELETE", (204, {}, b"")),
        ):
            bystander.route(method, "/*", answer)
            caldav_listener.route(method, "/other/*", answer)
            caldav_listener.route(method, "/calendars/work-other/*", answer)

        def malicious_report(request):
            root = ElementTree.fromstring(request.body)
            if root.tag == f"{{{CALDAV_NS}}}calendar-query":
                return _caldav_multistatus(
                    [
                        (href, f"<d:getetag>{escape(etag)}</d:getetag>")
                        for href, etag, _ in advertised
                    ]
                )
            if root.tag == f"{{{CALDAV_NS}}}calendar-multiget":
                entries = []
                for href_el in root.findall(f"{{{DAV_NS}}}href"):
                    path = (href_el.text or "").strip()
                    if path in by_path:
                        href, etag, body = by_path[path]
                        entries.append(
                            (
                                href,
                                f"<d:getetag>{escape(etag)}</d:getetag>"
                                f"<c:calendar-data>{escape(body.decode('utf-8'))}</c:calendar-data>",
                            )
                        )
                return _caldav_multistatus(entries)
            return 400, {"Content-Type": "text/plain"}, b"Unsupported REPORT"

        caldav_listener.route("REPORT", "/calendars/*", caldav._guard(malicious_report))

        _owner, client = _new_user_client(sync_instance, timezone="UTC")
        try:
            local_id = default_calendar_id(client)
            # Connect without a trailing slash to also cover new-event URL joining.
            connected = client.post(
                "/api/v1/calendars/caldav/connect",
                json={
                    "url": caldav.base_url,
                    "username": "alice",
                    "password": "cal-secret-v1",
                    "calendars": [{"url": f"{caldav.base_url}/calendars/work", "name": "Work"}],
                },
            )
            assert connected.status_code == 200, connected.text
            caldav_id = connected.json()[0]["id"]

            by_title = {ev["title"]: ev for ev in _events_in_calendar(client, caldav_id)}
            assert set(by_title) == {
                "Foreign Host Edit",
                "Foreign Host Delete",
                "Outside Path Event",
                "Prefix Sibling Event",
                "DotDot Traversal Event",
            }

            # Editing and moving a foreign-host event stays on the connected calendar server.
            edited = update_event(
                client, by_title["Foreign Host Edit"]["id"], title="Pinned Edit Saved"
            )
            assert edited.status_code == 200, edited.text
            assert (
                b"SUMMARY:Pinned Edit Saved"
                in caldav.stored_items("work")["foreign-edit.ics"].content
            )
            assert bystander.received == [], (
                f"CalDAV edit sent requests to foreign server: {bystander.received}"
            )

            moved = update_event(client, by_title["Foreign Host Edit"]["id"], calendar_id=local_id)
            assert moved.status_code == 200, moved.text
            assert "foreign-edit.ics" not in caldav.stored_items("work")
            assert bystander.received == [], (
                f"CalDAV move sent requests to foreign server: {bystander.received}"
            )

            # Deleting a foreign-host event hits the connected calendar server, never bystander.
            deleted = client.delete(
                f"/api/v1/calendars/events/{by_title['Foreign Host Delete']['id']}/delete"
            )
            assert deleted.status_code == 200, deleted.text
            assert "foreign-del.ics" not in caldav.stored_items("work")
            assert bystander.received == [], (
                f"CalDAV delete sent requests to foreign server: {bystander.received}"
            )

            # Events listed outside the calendar's own path are refused for edit, move and delete.
            for title in ("Outside Path Event", "Prefix Sibling Event", "DotDot Traversal Event"):
                event_id = by_title[title]["id"]
                edit_resp = update_event(client, event_id, title="Should Fail")
                move_resp = update_event(client, event_id, calendar_id=local_id)
                del_resp = client.delete(f"/api/v1/calendars/events/{event_id}/delete")
                for action, resp in (
                    ("edit", edit_resp),
                    ("move", move_resp),
                    ("delete", del_resp),
                ):
                    assert resp.status_code == 422, (
                        f"{action} of {title!r} outside the calendar was not refused: "
                        f"{resp.status_code} {resp.text}"
                    )
                    assert "outside of its calendar" in resp.text.lower(), resp.text

            outside_hits = [
                req
                for req in caldav_listener.received
                if req.path.startswith("/other/") or req.path.startswith("/calendars/work-other/")
            ]
            assert outside_hits == [], (
                f"Open WebUI sent requests outside the connected calendar: {outside_hits}"
            )
            assert bystander.received == []

            # Creating a new event on a calendar URL without a trailing slash writes inside it.
            created_new = create_event(
                client,
                caldav_id,
                title="Inside Slashless Calendar",
                start_at=to_ns(dt.datetime(2030, 6, 15, 10, 0, tzinfo=dt.timezone.utc)),
                end_at=to_ns(dt.datetime(2030, 6, 15, 11, 0, tzinfo=dt.timezone.utc)),
                meta=NO_REMINDER,
            )
            assert created_new.status_code == 200, created_new.text
            new_href = created_new.json()["data"]["href"]
            assert new_href.startswith(f"{caldav.base_url}/calendars/work/"), (
                f"new event on slashless calendar wrote outside it: {new_href}"
            )
            assert new_href.rsplit("/", 1)[-1] in caldav.stored_items("work")
        finally:
            client.close()


# ---------------------------------------------------------------- archived owners

# the scheduler polls every 10 s plus up to 2 s of jitter
SCHEDULER_POLL = 14.0


def _set_archived(target_instance, account, archived: bool) -> None:
    with admin_of(target_instance).client() as client:
        answered = client.post(f"/api/v1/users/{account.id}/{'archive' if archived else 'restore'}")
    assert answered.status_code == 200, answered.text
    assert bool(answered.json()["archived_at"]) is archived, answered.text


def _wait_for_fetches(listener: Listener, path: str, count: int, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and len(listener.requests_to(path)) < count:
        time.sleep(0.2)
    return len(listener.requests_to(path))


def test_an_archived_users_calendars_are_neither_refreshed_nor_published(
    sync_instance, listener, preserve
):
    """Regression test for #36243, fixed by #36256."""
    preserve("admin_config", on=sync_instance)
    _set_admin_flags(
        sync_instance,
        ENABLE_CALENDAR=True,
        ENABLE_CALENDAR_SUBSCRIPTIONS=True,
        ENABLE_CALENDAR_PUBLISHING=True,
    )
    feed = vcalendar(
        [vevent("archive@example.com", "Archive Check", "20300610T100000Z", "20300610T110000Z")],
        name="Fast Feed",
        refresh_interval="PT1S",
    )
    feed_url = _serve_ics(listener, "/fast.ics", {"body": feed})
    owner = create_user(sync_instance)
    with owner.client() as client:
        set_timezone(client, "UTC")
        subscribed = client.post("/api/v1/calendars/subscribe", json={"url": feed_url})
        assert subscribed.status_code == 200, subscribed.text
        subscription_id = subscribed.json()["id"]
        created = client.post("/api/v1/calendars/create", json={"name": "Public Plans"})
        assert created.status_code == 200, created.text
        local_id = created.json()["id"]
        published = client.post(f"/api/v1/calendars/{local_id}/publish")
        assert published.status_code == 200, published.text
    token = published.json()["data"]["publish"]["token"]
    published_url = f"{sync_instance.base_url}/api/v1/calendars/{local_id}/publish/{token}.ics"

    # the feed asks for a refresh every second, so each scheduler poll fetches it again
    assert _wait_for_fetches(listener, "/fast.ics", 2, 2 * SCHEDULER_POLL) >= 2, (
        "the scheduler never refreshed the subscribed calendar"
    )
    assert httpx.get(published_url, timeout=30.0).status_code == 200

    _set_archived(sync_instance, owner, True)
    try:
        # a refresh the scheduler started before the archive may still be landing
        time.sleep(1)
        fetched_before = len(listener.requests_to("/fast.ics"))
        served_archived = httpx.get(published_url, timeout=30.0)
        time.sleep(SCHEDULER_POLL)
        seen = {
            "published feed status": served_archived.status_code,
            "subscribed feed fetches": len(listener.requests_to("/fast.ics")) - fetched_before,
        }
        assert seen == {"published feed status": 404, "subscribed feed fetches": 0}, (
            f"an archived user's calendars are still published or refreshed: {seen}"
        )
    finally:
        _set_archived(sync_instance, owner, False)

    # Nearby: restored, the calendars refresh and publish again.
    assert _wait_for_fetches(listener, "/fast.ics", fetched_before + 1, 2 * SCHEDULER_POLL) > (
        fetched_before
    ), "the restored user's subscribed calendar was never refreshed again"
    assert httpx.get(published_url, timeout=30.0).status_code == 200
    restored = dataclasses.replace(owner, token=sign_in(sync_instance, owner.email, owner.password))
    with restored.client() as client:
        for calendar_id in (subscription_id, local_id):
            deleted = client.delete(f"/api/v1/calendars/{calendar_id}/delete")
            assert deleted.status_code == 200, deleted.text
