"""Calendar invitation and schedule regressions fixed in 0.11.0, seen through the API.

* `set_attendees` took each attendee's RSVP from the organiser's form and rewrote the whole
  attendee list, so an organiser could accept an invitation on the invitee's behalf and every
  edit reset an answer already given. The range listing also kept a declined invitation on the
  invitee's calendar (`9b635d8f3`, #27007).
* The schedule parser read FREQ out of the rule text case-sensitively, so a rule with lowercase
  keys was never snapped to clock boundaries, and it accepted rules it cannot run (`EXRULE`, two
  `RRULE` lines, `INTERVAL=0`) (`c4ae8c8`, `2d928df`, #27470). A far-past DTSTART is pinned by
  integration/security/test_recurrence_rule_parsing.py.
* The next runs were computed from the server's clock while the user's clock decided which were
  in the future, so for a user in a zone behind the server a quarter-hourly schedule's next run
  lay hours ahead (`b3aead2`, #26954).
* A Daily, Weekly or Monthly schedule from the picker carries no DTSTART, and dateutil anchored
  it on the server's clock at parse time, seconds included. So runs fell a few seconds past the
  chosen minute, and for a user behind the server's zone the first run moved to the next day,
  week or month (`c89336da5`, #32263, PR #32264). Such a rule is now anchored on the user's
  clock at the whole minute.

* A calendar reminder is delivered to the event's creator only while they can still open that
  calendar, while admin event webhooks still receive the reminder (`56f25e1f24`, #37324).

Automations are created switched off, so the scheduler never runs them.

Twin of unit/models/test_scheduling_and_calendar.py.

Discriminates: passes on dev bbfa876af; fails with each fix reverted (the form's status stored,
the declined filter dropped, FREQ scraped case-sensitively, the three refusals removed, the rule
anchored on the server's clock): an organiser's "accepted" sticks, an edit resets the RSVP, the
declined event stays listed, a lowercase rule runs off the clock, the unsupported rules are
stored or refused for another reason and the next run lies hours ahead. The picker schedules pass
on dev 5032e834e and fail with `c89336da5` reverted (the first run is a day, week or month late).
The reminder access check passes on dev 6d6b9a4720 and fails with `56f25e1f24` reverted (a creator
whose calendar access was revoked still receives the `calendar:alert` socket event and their user
notification webhook).
"""

from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from zoneinfo import ZoneInfo

import httpx
import pytest

from harness import automations
from harness.access import grant
from harness.actors import admin_of, create_user
from harness.backends import wait_until
from harness.calendar_api import (
    DAY_NS,
    HOUR_NS,
    MINUTE_NS,
    SECOND_NS,
    create_event,
    default_calendar_id,
    events_between,
    set_timezone,
    update_event,
)
from harness.listener import json_answer
from harness.socket_client import connected
from harness.web_retrieval import LOCAL_WEB_FETCH

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

# UTC-11 all year, so behind the clock of practically every server.
ZONE_BEHIND = "Pacific/Pago_Pago"
# The scheduler polls every 10 s plus up to 2 s of jitter.
SCHEDULER_POLL = 14.0


@pytest.fixture
def invitation(make_user):
    """An event an organiser created an hour from now, and the invitee's client."""
    organiser, invitee = make_user(), make_user()
    start = time.time_ns() + HOUR_NS
    with organiser.client() as organiser_client, invitee.client() as invitee_client:
        created = create_event(
            organiser_client,
            default_calendar_id(organiser_client),
            start_at=start,
            end_at=start + HOUR_NS,
            attendees=[{"user_id": invitee.id}],
        )
        assert created.status_code == 200, created.text
        yield organiser_client, invitee_client, invitee.id, created.json()["id"]


def _listed(client: httpx.Client) -> dict[str, dict]:
    now = time.time_ns()
    return {event["id"]: event for event in events_between(client, now - DAY_NS, now + DAY_NS)}


def _status_of(client: httpx.Client, event_id: str, user_id: str) -> str | None:
    """The attendee's RSVP as their own calendar lists it."""
    attendees = _listed(client)[event_id]["attendees"]
    return next((entry["status"] for entry in attendees if entry["user_id"] == user_id), None)


def _rsvp(client: httpx.Client, event_id: str, status: str) -> None:
    answered = client.post(f"/api/v1/calendars/events/{event_id}/rsvp", json={"status": status})
    assert answered.status_code == 200, answered.text


# ---------------------------------------------------------------- narrow: RSVP is the invitee's


def test_an_organiser_cannot_accept_on_the_invitees_behalf(make_user):
    organiser, invitee = make_user(), make_user()
    start = time.time_ns() + HOUR_NS
    with organiser.client() as client:
        created = create_event(
            client,
            default_calendar_id(client),
            start_at=start,
            attendees=[{"user_id": invitee.id, "status": "accepted"}],
        )
    assert created.status_code == 200, created.text

    with invitee.client() as client:
        status = _status_of(client, created.json()["id"], invitee.id)
    assert status == "pending", f"the organiser answered the invitation for the invitee: {status}"


def test_an_edit_keeps_the_answer_the_invitee_gave(invitation, make_user):
    organiser_client, invitee_client, invitee_id, event_id = invitation
    _rsvp(invitee_client, event_id, "accepted")

    edited = update_event(
        organiser_client,
        event_id,
        attendees=[{"user_id": invitee_id}, {"user_id": make_user().id}],
    )

    assert edited.status_code == 200, edited.text
    assert _status_of(invitee_client, event_id, invitee_id) == "accepted", (
        "editing the attendee list reset an RSVP the invitee had already given"
    )


def test_a_declined_invitation_leaves_the_invitees_calendar(invitation):
    organiser_client, invitee_client, _, event_id = invitation
    assert event_id in _listed(invitee_client)

    _rsvp(invitee_client, event_id, "declined")

    assert event_id not in _listed(invitee_client), (
        "a declined invitation is still listed on the invitee's calendar"
    )
    assert event_id in _listed(organiser_client), "declining removed the organiser's event"


# ---------------------------------------------------------------- broad


@pytest.mark.parametrize("sent", ["accepted", "declined", "tentative", "pending"])
def test_no_status_the_organiser_sends_replaces_the_invitees(invitation, sent):
    organiser_client, invitee_client, invitee_id, event_id = invitation
    given = "accepted" if sent == "tentative" else "tentative"
    _rsvp(invitee_client, event_id, given)

    edited = update_event(
        organiser_client, event_id, attendees=[{"user_id": invitee_id, "status": sent}]
    )

    assert edited.status_code == 200, edited.text
    assert _status_of(invitee_client, event_id, invitee_id) == given


@pytest.mark.parametrize("status", ["pending", "accepted", "tentative"])
def test_every_answer_but_declined_keeps_the_event_listed(invitation, status):
    _, invitee_client, _, event_id = invitation

    _rsvp(invitee_client, event_id, status)

    assert event_id in _listed(invitee_client)


# ---------------------------------------------------------------- nearby


def test_attendee_meta_is_still_the_organisers_to_write(make_user):
    organiser, invitee = make_user(), make_user()
    with organiser.client() as client:
        created = create_event(
            client,
            default_calendar_id(client),
            start_at=time.time_ns() + HOUR_NS,
            attendees=[{"user_id": invitee.id, "meta": {"role": "chair"}}],
        )
    assert created.status_code == 200, created.text
    assert [(entry["status"], entry["meta"]) for entry in created.json()["attendees"]] == [
        ("pending", {"role": "chair"})
    ]


# ---------------------------------------------------------------- schedules


@pytest.fixture
def scheduler(make_user, preserve, admin):
    """`scheduler(rule, zone)` creates a switched-off automation as a fresh user in `zone`."""
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["automations"] = True
        granted = client.post("/api/v1/users/default/permissions", json=permissions)
    assert granted.status_code == 200, granted.text
    created: list[tuple[httpx.Client, str]] = []

    def create(rule: str, zone: str = "UTC") -> httpx.Response:
        client = make_user().client()
        set_timezone(client, zone)
        response = client.post(
            "/api/v1/automations/create",
            json={
                "name": "schedule",
                "is_active": False,
                "data": automations.data("ping", rrule=rule),
            },
        )
        if response.status_code == 200:
            created.append((client, response.json()["id"]))
        else:
            client.close()
        return response

    yield create
    for client, automation_id in created:
        client.delete(f"/api/v1/automations/{automation_id}/delete")
        client.close()


def _next_runs(response: httpx.Response, zone: str) -> list[dt.datetime]:
    assert response.status_code == 200, response.text
    return [
        dt.datetime.fromtimestamp(run / SECOND_NS, ZoneInfo(zone))
        for run in response.json()["next_runs"]
    ]


@pytest.mark.parametrize(
    ("rule", "step"),
    [
        ("RRULE:freq=MINUTELY;interval=5", dt.timedelta(minutes=5)),
        ("RRULE:freq=SECONDLY;interval=10", dt.timedelta(seconds=10)),
        ("RRULE:freq=HOURLY;interval=6", dt.timedelta(hours=6)),
        ("RRULE:FREQ=MINUTELY;INTERVAL=20", dt.timedelta(minutes=20)),
    ],
    ids=["minutely-lowercase", "secondly-lowercase", "hourly-lowercase", "minutely-uppercase"],
)
def test_a_sub_daily_rule_runs_on_clock_boundaries_in_either_case(scheduler, rule, step):
    runs = _next_runs(scheduler(rule), "UTC")
    midnight = runs[0].replace(hour=0, minute=0, second=0, microsecond=0)

    off_boundary = [run for run in runs if (run - midnight) % step]
    assert not off_boundary, f"{rule!r} runs off its {step} clock boundaries: {off_boundary}"
    assert {later - earlier for earlier, later in zip(runs, runs[1:])} == {step}


def test_a_quarter_hourly_rule_runs_next_within_the_quarter_hour_in_the_users_zone(scheduler):
    now = dt.datetime.now(ZoneInfo(ZONE_BEHIND))
    # the server shares this process's clock
    assert now.utcoffset() < dt.datetime.now().astimezone().utcoffset()

    runs = _next_runs(scheduler("RRULE:FREQ=MINUTELY;INTERVAL=15", ZONE_BEHIND), ZONE_BEHIND)

    # a few seconds of slack for a quarter-hour turning while the request is served
    assert dt.timedelta(0) < runs[0] - now <= dt.timedelta(minutes=15, seconds=30), (
        f"the next run is {runs[0] - now} away for a user in {ZONE_BEHIND}: the schedule was "
        "anchored on the server's clock"
    )
    assert (runs[0].minute % 15, runs[0].second) == (0, 0)
    assert {later - earlier for earlier, later in zip(runs, runs[1:])} == {dt.timedelta(minutes=15)}


@pytest.mark.parametrize(
    ("rule", "refusal"),
    [
        ("RRULE:FREQ=DAILY\nEXRULE:FREQ=WEEKLY", "EXRULE is not supported"),
        ("RRULE:FREQ=DAILY\nRRULE:FREQ=HOURLY", "only one RRULE is supported"),
        ("RRULE:FREQ=MINUTELY;INTERVAL=0", "INTERVAL must be a positive integer"),
        ("RRULE:FREQ=SECONDLY;INTERVAL=-1", "INTERVAL must be a positive integer"),
    ],
    ids=["exrule", "two-rrules", "zero-interval", "negative-interval"],
)
def test_a_rule_the_scheduler_cannot_run_is_refused_by_name(scheduler, rule, refusal):
    response = scheduler(rule)

    assert response.status_code == 400, f"{rule!r} was stored: {response.text}"
    assert refusal in response.json()["detail"]


def _picked_minute(zone: str) -> dt.datetime:
    """A whole minute an hour from now on the user's clock, as the picker would choose it."""
    return (dt.datetime.now(ZoneInfo(zone)) + dt.timedelta(hours=1)).replace(
        second=0, microsecond=0
    )


def _assert_first_run_is_the_picked_minute(runs: list[dt.datetime], picked: dt.datetime) -> None:
    assert runs[0] == picked, (
        f"the schedule picked for {picked} first runs at {runs[0]}: anchored on the server's "
        "clock instead of the user's (#32263)"
    )
    assert {(run.minute, run.second) for run in runs} == {(picked.minute, 0)}


def test_a_daily_rule_still_steps_a_day(scheduler):
    picked = _picked_minute(ZONE_BEHIND)
    rule = f"RRULE:FREQ=DAILY;BYHOUR={picked.hour};BYMINUTE={picked.minute}"

    runs = _next_runs(scheduler(rule, ZONE_BEHIND), ZONE_BEHIND)

    _assert_first_run_is_the_picked_minute(runs, picked)
    assert {later - earlier for earlier, later in zip(runs, runs[1:])} == {dt.timedelta(days=1)}


WEEKDAYS = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]


@pytest.mark.parametrize("frequency", ["WEEKLY", "MONTHLY"])
def test_a_weekly_or_monthly_rule_first_runs_at_the_picked_minute(scheduler, frequency):
    picked = _picked_minute(ZONE_BEHIND)
    day = (
        f"BYDAY={WEEKDAYS[picked.weekday()]}"
        if frequency == "WEEKLY"
        else f"BYMONTHDAY={picked.day}"
    )
    rule = f"RRULE:FREQ={frequency};{day};BYHOUR={picked.hour};BYMINUTE={picked.minute}"

    runs = _next_runs(scheduler(rule, ZONE_BEHIND), ZONE_BEHIND)

    _assert_first_run_is_the_picked_minute(runs, picked)


# ---------------------------------------------------------------- reminder access (#37324)


@pytest.fixture(scope="module")
def fetching_instance(instance_with):
    return instance_with(LOCAL_WEB_FETCH)


def _save_setting(client: httpx.Client, path: str, **changes) -> None:
    current = client.get(path)
    assert current.status_code == 200, current.text
    saved = client.post(path, json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def _socket_calendar_alert_ids(events: list[dict]) -> list[str]:
    ids = []
    for entry in list(events):
        payload = entry.get("data")
        if isinstance(payload, dict) and payload.get("type") == "calendar:alert":
            alert = payload.get("data") or {}
            if "event_id" in alert:
                ids.append(alert["event_id"])
    return ids


@pytest.mark.slow
def test_a_reminder_reaches_the_creator_only_while_they_can_open_the_calendar(
    fetching_instance, listener, preserve
):
    """Regression test for #37324 (56f25e1f24): revoking calendar access stops creator reminders."""
    preserve("admin_config", "permissions", on=fetching_instance)
    admin = admin_of(fetching_instance)
    with admin.client() as admin_client:
        _save_setting(
            admin_client,
            "/api/v1/auths/admin/config",
            ENABLE_CALENDAR=True,
            ENABLE_USER_WEBHOOKS=True,
            ENABLE_NOTIFICATIONS=True,
        )
        perms = admin_client.get("/api/v1/users/default/permissions").json()
        _save_setting(
            admin_client,
            "/api/v1/users/default/permissions",
            features={**perms["features"], "webhooks": True},
        )

    admin_path = f"/admin-cal-alert-{uuid.uuid4().hex[:8]}"
    creator_path = f"/creator-cal-alert-{uuid.uuid4().hex[:8]}"
    listener.route("POST", admin_path, json_answer({}))
    listener.route("POST", creator_path, json_answer({}))

    with admin.client() as admin_client:
        hook = admin_client.post(
            "/api/events/webhooks",
            json={
                "name": "Calendar Alerts",
                "url": f"{listener.base_url}{admin_path}",
                "events": ["calendar.alert_triggered"],
            },
        )
        assert hook.status_code == 200, hook.text
        webhook_id = hook.json()["id"]

    owner = create_user(fetching_instance)
    creator = create_user(fetching_instance)
    revoked_title = f"Revoked Reminder {uuid.uuid4().hex[:8]}"
    kept_title = f"Kept Reminder {uuid.uuid4().hex[:8]}"

    try:
        with owner.client() as owner_client, creator.client() as creator_client:
            set_timezone(owner_client, "UTC")
            set_timezone(creator_client, "UTC")

            target = creator_client.post(
                "/api/v1/notifications/targets",
                json={
                    "id": "cal-reminders",
                    "config": {"url": f"{listener.base_url}{creator_path}"},
                    "events": ["calendar.alert_triggered"],
                    "delivery": "always",
                },
            )
            assert target.status_code == 200, target.text

            rw_grants = [grant("user", creator.id, "read"), grant("user", creator.id, "write")]
            revoked_cal = owner_client.post(
                "/api/v1/calendars/create",
                json={"name": "Revoked Shared", "access_grants": rw_grants},
            )
            kept_cal = owner_client.post(
                "/api/v1/calendars/create",
                json={"name": "Kept Shared", "access_grants": rw_grants},
            )
            assert revoked_cal.status_code == 200, revoked_cal.text
            assert kept_cal.status_code == 200, kept_cal.text
            revoked_cal_id = revoked_cal.json()["id"]
            kept_cal_id = kept_cal.json()["id"]

            # Place both events far ahead so the scheduler cannot fire before access changes.
            later = time.time_ns() + HOUR_NS
            revoked_ev = create_event(
                creator_client,
                revoked_cal_id,
                title=revoked_title,
                start_at=later,
                end_at=later + HOUR_NS,
                meta={"alert_minutes": 1},
            )
            kept_ev = create_event(
                creator_client,
                kept_cal_id,
                title=kept_title,
                start_at=later,
                end_at=later + HOUR_NS,
                meta={"alert_minutes": 1},
            )
            assert revoked_ev.status_code == 200, revoked_ev.text
            assert kept_ev.status_code == 200, kept_ev.text
            revoked_event_id = revoked_ev.json()["id"]
            kept_event_id = kept_ev.json()["id"]

            # Remove access on the first calendar; keep read-only access on the second.
            assert (
                owner_client.post(
                    f"/api/v1/calendars/{revoked_cal_id}/access/update",
                    json={"access_grants": []},
                ).status_code
                == 200
            )
            assert (
                owner_client.post(
                    f"/api/v1/calendars/{kept_cal_id}/access/update",
                    json={"access_grants": [grant("user", creator.id, "read")]},
                ).status_code
                == 200
            )

            with connected(creator) as sock:
                due_start = time.time_ns() + 2 * MINUTE_NS
                due_end = due_start + 30 * MINUTE_NS
                for event_id in (revoked_event_id, kept_event_id):
                    updated = update_event(
                        owner_client,
                        event_id,
                        start_at=due_start,
                        end_at=due_end,
                        meta={"alert_minutes": 2},
                    )
                    assert updated.status_code == 200, updated.text

                def expected_deliveries_arrived() -> bool:
                    admin_ids = {
                        req.json()["subject"]["id"] for req in listener.requests_to(admin_path)
                    }
                    creator_bodies = [
                        json.dumps(req.json()) for req in listener.requests_to(creator_path)
                    ]
                    return (
                        {revoked_event_id, kept_event_id} <= admin_ids
                        and any(kept_title in body for body in creator_bodies)
                        and kept_event_id in _socket_calendar_alert_ids(sock.events)
                    )

                assert wait_until(expected_deliveries_arrived, timeout=2 * SCHEDULER_POLL), (
                    "expected calendar reminders never arrived: "
                    f"admin={[r.json()['subject']['id'] for r in listener.requests_to(admin_path)]}"
                    f", creator_hook={len(listener.requests_to(creator_path))}, "
                    f"socket={_socket_calendar_alert_ids(sock.events)}"
                )
                # A late delivery for the revoked event from the same poll would still be in flight.
                time.sleep(2)
                socket_ids = _socket_calendar_alert_ids(sock.events)

            creator_hook_bodies = [
                json.dumps(req.json()) for req in listener.requests_to(creator_path)
            ]
            inbox = creator_client.get("/api/v1/notifications/inbox", params={"limit": 50})
            assert inbox.status_code == 200, inbox.text
            inbox_object_ids = [item.get("object_id") for item in inbox.json()["items"]]

        admin_ids = {req.json()["subject"]["id"] for req in listener.requests_to(admin_path)}
        assert {revoked_event_id, kept_event_id} <= admin_ids, (
            f"admin event webhook missed a calendar reminder: {admin_ids}"
        )
        assert kept_event_id in socket_ids
        assert revoked_event_id not in socket_ids, (
            f"revoked calendar reminder reached creator over Socket.IO: {socket_ids}"
        )
        assert any(kept_title in body for body in creator_hook_bodies)
        assert not any(revoked_title in body for body in creator_hook_bodies), (
            f"revoked calendar reminder reached creator's notification webhook: "
            f"{creator_hook_bodies}"
        )
        assert revoked_event_id not in inbox_object_ids, (
            f"revoked calendar reminder reached creator's inbox: {inbox_object_ids}"
        )
    finally:
        with admin.client() as admin_client:
            admin_client.delete(f"/api/events/webhooks/{webhook_id}")
