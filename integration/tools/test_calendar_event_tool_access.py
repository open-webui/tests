"""Regression: the chat tools that change or delete a calendar event skipped the access check.

Fix `52533c567` (#31537) makes calendar event updates and deletes check the event's calendar the
way the calendar API does: its owner and admins pass, anyone else needs a write grant on the
calendar. Before, whoever had created the event passed without any grant (a writer whose access
was withdrawn kept editing and deleting their old events), and the calendar's owner was asked for
a grant like everyone else (so they could not change an event a writer created). Commit
`d11d602db` consolidated `create_calendar_event`, `update_calendar_event` and
`delete_calendar_event` into `manage_calendar_event`, and `5180e8140` moved it onto the calendar
API's own check, whose refusal reads "Access denied".

Also covers `list_calendars` (visibility and `writable` flags for owned, shared read-only, shared
writable, CalDAV and subscribed iCal calendars, fixed in `df583bb55` / #35820 for #35812) and
`manage_calendar_event` (`method="create"`) with `rrule` expanded across a date range.

Since `5180e8140` an update naming another `calendar_id` moves the event there, keeping its title
and time, when the account may write both calendars: the owner between their own, a writer into
their own, and onto a CalDAV calendar, whose server then holds the event. A move into a calendar
shared read-only, into a subscription or by a writer whose grant was withdrawn is refused and the
event stays. Before, the tool answered success and left the event where it was.

Discriminates: passes on dev a5f6748ce, fails with `52533c567` reverted (a writer whose grant was
withdrawn still changes and deletes the event they created, and the owner is refused on an event
a writer created). On dev ee4b7d5e0, letting the event's creator past the tool's check fails both
former-writer tests. On dev a5f6748ce, hardcoding `writable=True` in `list_calendars` fails the
shared read-only test, reverting `df583bb55` fails the subscribed-calendar `writable` test, and
dropping `rrule` in `manage_calendar_event` fails the recurring expansion test. Both move tests
pass on dev d1afcc925 and fail on `5180e8140`'s parent (the move is reported and not made); in a
backend copy of d1afcc925 skipping the write check on the new calendar fails both (the event goes
into the read-only calendar and into the subscription).
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from harness.access import grant
from harness.actors import create_user
from harness.caldav_server import serve_caldav, vcalendar, vevent
from harness.calendar_api import (
    create_event,
    default_calendar_id,
    events_between,
    set_timezone,
    to_ns,
    to_utc,
)
from harness.tool_calls import run_tool
from harness.web_retrieval import LOCAL_WEB_FETCH

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

START_NS = 1_900_000_000 * 1_000_000_000  # a fixed day in 2030


def _write_grants(member) -> list[dict]:
    return [grant("user", member.id, "read"), grant("user", member.id, "write")]


def _call(actor, upstream, tool: str, **arguments):
    """The result the builtin tool returned when the model called it for `actor`."""
    with actor.client() as client:
        result = run_tool(client, upstream, tool, arguments)
    return json.loads(result)


def _shared_calendar(owner, writer) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/calendars/create",
            json={"name": "Team", "access_grants": _write_grants(writer)},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _event_by(author, calendar_id: str) -> str:
    with author.client() as client:
        created = create_event(client, calendar_id, title="Planning", start_at=START_NS)
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _withdraw_grants(owner, calendar_id: str) -> None:
    with owner.client() as client:
        updated = client.post(
            f"/api/v1/calendars/{calendar_id}/access/update", json={"access_grants": []}
        )
    assert updated.status_code == 200, updated.text


def _stored_event(owner, event_id: str):
    with owner.client() as client:
        return client.get(f"/api/v1/calendars/events/{event_id}")


def _refused_for_access(result: dict) -> bool:
    """The model is told it lacks access, so it cannot claim the event is missing or changed."""
    return list(result) == ["error"] and "access denied" in result["error"].lower()


@pytest.fixture
def team(make_user):
    """(owner, writer, id of the owner's calendar shared with the writer)."""
    owner, writer = make_user(), make_user()
    return owner, writer, _shared_calendar(owner, writer)


def test_a_former_writer_cannot_change_the_event_they_created(team, upstream):
    owner, writer, calendar_id = team
    event_id = _event_by(writer, calendar_id)
    _withdraw_grants(owner, calendar_id)

    refused = _call(
        writer,
        upstream,
        "manage_calendar_event",
        method="update",
        id=event_id,
        event={"title": "Hijacked"},
    )

    assert _refused_for_access(refused), f"the former writer was not refused: {refused}"
    stored = _stored_event(owner, event_id).json()
    assert stored["title"] == "Planning", f"the former writer changed the event: {stored}"


def test_a_former_writer_cannot_delete_the_event_they_created(team, upstream):
    owner, writer, calendar_id = team
    event_id = _event_by(writer, calendar_id)
    _withdraw_grants(owner, calendar_id)

    refused = _call(writer, upstream, "manage_calendar_event", method="delete", id=event_id)

    assert _refused_for_access(refused), f"the former writer was not refused: {refused}"
    stored = _stored_event(owner, event_id)
    assert stored.status_code == 200, f"the former writer deleted the event: {stored.text}"


def test_the_calendars_owner_changes_an_event_a_writer_created(team, upstream):
    owner, writer, calendar_id = team
    event_id = _event_by(writer, calendar_id)

    updated = _call(
        owner,
        upstream,
        "manage_calendar_event",
        method="update",
        id=event_id,
        event={"title": "Reviewed"},
    )

    assert "error" not in updated, updated
    assert _stored_event(owner, event_id).json()["title"] == "Reviewed"


def test_the_calendars_owner_deletes_an_event_a_writer_created(team, upstream):
    owner, writer, calendar_id = team
    event_id = _event_by(writer, calendar_id)

    deleted = _call(owner, upstream, "manage_calendar_event", method="delete", id=event_id)

    assert deleted["status"] == "success", deleted
    assert _stored_event(owner, event_id).status_code == 404


def test_a_current_writer_changes_and_deletes_an_event_the_owner_created(team, upstream):
    owner, writer, calendar_id = team
    event_id = _event_by(owner, calendar_id)

    updated = _call(
        writer,
        upstream,
        "manage_calendar_event",
        method="update",
        id=event_id,
        event={"title": "Moved"},
    )
    title_after_update = _stored_event(owner, event_id).json()["title"]
    deleted = _call(writer, upstream, "manage_calendar_event", method="delete", id=event_id)

    assert "error" not in updated, updated
    assert title_after_update == "Moved"
    assert deleted["status"] == "success", deleted
    assert _stored_event(owner, event_id).status_code == 404


def test_a_reader_cannot_change_or_delete_an_event_in_the_shared_calendar(
    team, make_user, upstream
):
    owner, _, calendar_id = team
    reader = make_user()
    with owner.client() as client:
        client.post(
            f"/api/v1/calendars/{calendar_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        ).raise_for_status()
    event_id = _event_by(owner, calendar_id)

    updated = _call(
        reader,
        upstream,
        "manage_calendar_event",
        method="update",
        id=event_id,
        event={"title": "x"},
    )
    deleted = _call(reader, upstream, "manage_calendar_event", method="delete", id=event_id)

    assert _refused_for_access(updated), f"the reader's change was not refused: {updated}"
    assert _refused_for_access(deleted), f"the reader's delete was not refused: {deleted}"
    stored = _stored_event(owner, event_id)
    assert stored.status_code == 200, f"the reader deleted the event: {stored.text}"
    assert stored.json()["title"] == "Planning", f"the reader changed the event: {stored.json()}"


def _move(actor, upstream, event_id: str, calendar_id: str) -> dict:
    """What the tool answered when the model moved the event into `calendar_id` for `actor`."""
    return _call(
        actor,
        upstream,
        "manage_calendar_event",
        method="update",
        id=event_id,
        event={"calendar_id": calendar_id},
    )


def _placed(actor, event_id: str) -> tuple[str, str, int]:
    """The stored event's calendar, title and start, as `actor` reads it."""
    stored = _stored_event(actor, event_id)
    assert stored.status_code == 200, stored.text
    event = stored.json()
    return event["calendar_id"], event["title"], event["start_at"]


def test_the_assistant_moves_an_event_only_into_a_calendar_the_account_may_write(
    team, make_user, upstream
):
    owner, writer, team_id = team
    outsider = make_user()
    with outsider.client() as client:
        board = client.post(
            "/api/v1/calendars/create",
            json={
                "name": "Board",
                "access_grants": [
                    grant("user", owner.id, "read"),
                    grant("user", writer.id, "read"),
                ],
            },
        )
    assert board.status_code == 200, board.text
    board_id = board.json()["id"]
    with owner.client() as client:
        errands = client.post("/api/v1/calendars/create", json={"name": "Errands"})
    assert errands.status_code == 200, errands.text
    errands_id = errands.json()["id"]
    with writer.client() as client:
        writer_own = client.post("/api/v1/calendars/create", json={"name": "Mine"})
    assert writer_own.status_code == 200, writer_own.text
    writer_personal = writer_own.json()["id"]

    event_id = _event_by(owner, team_id)
    moved = _move(owner, upstream, event_id, errands_id)
    assert moved.get("status") == "success", f"the owner could not move the event: {moved}"
    assert moved["calendar_id"] == errands_id, f"the reported move left the calendar: {moved}"
    assert _placed(owner, event_id) == (errands_id, "Planning", START_NS), (
        "the event did not land in the other calendar unchanged"
    )

    refused = _move(owner, upstream, event_id, board_id)
    assert _refused_for_access(refused), f"a move into a read-only calendar went through: {refused}"
    assert _placed(owner, event_id)[0] == errands_id, "a refused move still left the calendar"

    shared_id = _event_by(owner, team_id)
    taken = _move(writer, upstream, shared_id, writer_personal)
    assert taken.get("status") == "success", f"the writer could not move it to their own: {taken}"
    assert _placed(writer, shared_id) == (writer_personal, "Planning", START_NS)

    kept_id = _event_by(owner, team_id)
    _withdraw_grants(owner, team_id)
    withdrawn = _move(writer, upstream, kept_id, writer_personal)
    assert _refused_for_access(withdrawn), f"a former writer moved the event: {withdrawn}"
    assert _placed(owner, kept_id)[0] == team_id, "a former writer took the event away"


@pytest.fixture(scope="module")
def fetching_instance(instance_with):
    return instance_with(LOCAL_WEB_FETCH)


def test_list_calendars_returns_only_readable_calendars_with_accurate_writable_flags(
    make_user, upstream
):
    owner, member = make_user(), make_user()
    with member.client() as member_client:
        personal_id = default_calendar_id(member_client)
    with owner.client() as owner_client:
        private = owner_client.post("/api/v1/calendars/create", json={"name": "Owner Private"})
        read_only = owner_client.post(
            "/api/v1/calendars/create",
            json={"name": "Team Read", "access_grants": [grant("user", member.id, "read")]},
        )
        writable = owner_client.post(
            "/api/v1/calendars/create",
            json={"name": "Team Write", "access_grants": _write_grants(member)},
        )
    assert private.status_code == 200, private.text
    assert read_only.status_code == 200, read_only.text
    assert writable.status_code == 200, writable.text

    listed = _call(member, upstream, "list_calendars")
    assert "calendars" in listed, listed
    by_name = {cal["name"]: cal for cal in listed["calendars"]}

    assert "Owner Private" not in by_name, f"unshared private calendar leaked: {by_name}"
    assert by_name["Personal"]["id"] == personal_id
    assert by_name["Personal"]["is_default"] is True
    assert by_name["Personal"]["writable"] is True
    assert by_name["Team Write"]["id"] == writable.json()["id"]
    assert by_name["Team Write"]["writable"] is True
    assert by_name["Team Read"]["id"] == read_only.json()["id"]
    assert by_name["Team Read"]["writable"] is False


def test_list_calendars_marks_a_subscribed_calendar_as_not_writable(fetching_instance, listener):
    """open-webui/open-webui#35812: read-only iCal subscriptions must report writable=False."""
    feed = vcalendar(
        [vevent("sub-1@example.com", "Holiday", "20300510", "20300511", all_day=True)],
        name="Holiday Feed",
    )
    listener.route("GET", "/holidays.ics", (200, {"Content-Type": "text/calendar"}, feed))
    caldav = serve_caldav(listener)
    member = create_user(fetching_instance)
    with member.client() as client:
        subscribed = client.post(
            "/api/v1/calendars/subscribe", json={"url": f"{listener.base_url}/holidays.ics"}
        )
        assert subscribed.status_code == 200, subscribed.text
        sub_id = subscribed.json()["id"]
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

        listed = _call(member, fetching_instance.upstream, "list_calendars")
        refused = _call(
            member,
            fetching_instance.upstream,
            "manage_calendar_event",
            method="create",
            event={
                "title": "Blocked On Sub",
                "start": "2030-05-12 09:00",
                "calendar_id": sub_id,
                "reminder_minutes": -1,
            },
        )

    assert "error" in refused, f"manage_calendar_event allowed writing to a subscription: {refused}"
    by_id = {cal["id"]: cal for cal in listed["calendars"]}
    assert caldav_id in by_id and by_id[caldav_id]["writable"] is True, by_id
    assert sub_id in by_id, listed
    assert by_id[sub_id]["writable"] is False, (
        f"list_calendars reported a read-only iCal subscription as writable: {by_id[sub_id]}"
    )


def test_the_assistant_moves_an_event_onto_a_caldav_calendar_but_never_into_a_subscription(
    fetching_instance, listener
):
    feed = vcalendar(
        [vevent("move-1@example.com", "Ferry", "20300510", "20300511", all_day=True)],
        name="Ferry Feed",
    )
    listener.route("GET", "/ferries.ics", (200, {"Content-Type": "text/calendar"}, feed))
    caldav = serve_caldav(listener)
    member = create_user(fetching_instance)
    upstream = fetching_instance.upstream
    with member.client() as client:
        personal_id = default_calendar_id(client)
        subscribed = client.post(
            "/api/v1/calendars/subscribe", json={"url": f"{listener.base_url}/ferries.ics"}
        )
        assert subscribed.status_code == 200, subscribed.text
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
    event_id = _event_by(member, personal_id)

    refused = _move(member, upstream, event_id, subscribed.json()["id"])
    assert set(refused) == {"error"}, f"an event was moved into a subscription: {refused}"
    assert _placed(member, event_id)[0] == personal_id, "a refused move still left the calendar"

    moved = _move(member, upstream, event_id, caldav_id)
    assert moved.get("status") == "success", f"the move onto the CalDAV calendar failed: {moved}"
    assert _placed(member, event_id)[0] == caldav_id
    on_server = [item.content.decode() for item in caldav.stored_items("work").values()]
    assert any("SUMMARY:Planning" in item for item in on_server), (
        f"the CalDAV server never got the moved event: {on_server}"
    )


def test_create_calendar_event_with_rrule_expands_occurrences_across_a_range(make_user, upstream):
    owner = make_user()
    with owner.client() as client:
        set_timezone(client, "UTC")

    created = _call(
        owner,
        upstream,
        "manage_calendar_event",
        method="create",
        event={
            "title": "Weekly Standup",
            "start": "2030-05-06 09:00",
            "end": "2030-05-06 10:00",
            "rrule": "FREQ=WEEKLY;BYDAY=MO,WE",
            "reminder_minutes": -1,
        },
    )
    assert created.get("status") == "success", created
    assert created["rrule"] == "FREQ=WEEKLY;BYDAY=MO,WE"
    event_id = created["id"]

    searched = _call(
        owner,
        upstream,
        "search_calendar_events",
        start="2030-05-06 00:00",
        end="2030-05-20 00:00",
        count=10,
    )
    expected_starts = [
        "2030-05-06 09:00",
        "2030-05-08 09:00",
        "2030-05-13 09:00",
        "2030-05-15 09:00",
    ]
    tool_occurrences = [ev for ev in searched["events"] if ev["id"] == event_id]
    assert [ev["start"] for ev in tool_occurrences] == expected_starts, tool_occurrences
    assert {ev["end"] for ev in tool_occurrences} == {
        s.replace("09:00", "10:00") for s in expected_starts
    }

    range_start = to_ns(dt.datetime(2030, 5, 6, 0, 0, tzinfo=dt.timezone.utc))
    range_end = to_ns(dt.datetime(2030, 5, 20, 0, 0, tzinfo=dt.timezone.utc))
    with owner.client() as client:
        api_occurrences = [
            ev for ev in events_between(client, range_start, range_end) if ev["id"] == event_id
        ]
    assert [to_utc(ev["start_at"]).strftime("%Y-%m-%d %H:%M") for ev in api_occurrences] == (
        expected_starts
    )
