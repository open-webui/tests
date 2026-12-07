"""Regression: an automation's repeat step must come from the rule dateutil parsed.

open-webui 0.11.1 fix `067114c28`: `_parse_rule` scraped FREQ and INTERVAL out of the RRULE
text and only moved a far-past DTSTART up to the present when that scrape said SECONDLY,
MINUTELY or HOURLY. dateutil accepts more than the scrape (lowercase keywords, a leading
space), so a crafted rule parsed as a one-second recurrence from the year 2000 and the first
`.after(now)` walked about 8x10^8 occurrences. The same rewrite dropped the timezone dateutil
keeps on a `DTSTART;TZID=...` line, which had made such a rule fail against the naive "now".

Every rule here goes through POST /api/v1/automations/create, which validates it and returns
the next runs. The instance is this module's own and the client timeout is short: on a
checkout without the fix (or without the 2 s evaluation budget) the crafted rule may wedge
the server.

The Calendar expands a recurring event's rule for the range it lists. A rule that passes the
check on save (its next two runs come at once) can still take minutes to expand from an old
start, and the listing did that inline, so the whole server stopped answering everyone until it
was done. Since ca3b5c515 the expansion runs under the same budget, and the month lists with the
other events while the server keeps answering (`test_an_event_slow_to_expand_...`).

Twin of unit/security/test_recurrence_rule_parsing.py.

Discriminates: passes on dev bbfa876af, fails with the pre-`067114c28` text scrape restored
(the TZID rules give 400, both crafted rules run out the 2 s budget and give 400). The slow
event test passes on dev eba8cf55a and fails on dev affe67b7d, before ca3b5c515 (a calendar
request sent while the month is listed gets no answer within 5 s).
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from harness import automations
from harness.actors import create_user
from harness.calendar_api import NO_REMINDER, create_event, default_calendar_id, to_ns

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

SECOND_NS = 1_000_000_000
FAR_PAST_START = "DTSTART:20000101T000000"
MIN_INTERVAL_SECONDS = 600


@pytest.fixture(scope="module")
def automations_instance(instance_with):
    return instance_with(
        {
            "USER_PERMISSIONS_FEATURES_AUTOMATIONS": "true",
            "AUTOMATION_MIN_INTERVAL": str(MIN_INTERVAL_SECONDS),
        }
    )


@pytest.fixture
def create(automations_instance):
    """`create(rule, actor=None)` posts an inactive automation; the admin bypasses limits."""

    def post(rule: str, actor=None):
        token = actor.token if actor else None
        with automations_instance.client(token) as client:
            client.timeout = 30.0
            return client.post(
                "/api/v1/automations/create",
                json={
                    "name": "schedule",
                    "is_active": False,
                    "data": automations.data("ping", rrule=rule),
                },
            )

    return post


def _runs(response) -> list[datetime]:
    assert response.status_code == 200, response.text
    return [datetime.fromtimestamp(run / SECOND_NS) for run in response.json()["next_runs"]]


def _steps(runs: list[datetime]) -> set[timedelta]:
    return {later - earlier for earlier, later in zip(runs, runs[1:])}


def _local(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%S")


# dateutil reads both as one-second rules; a text scrape of FREQ sees neither.
@pytest.mark.parametrize(
    "crafted_rule",
    ["RRULE:freq=secondly;interval=1", " RRULE:FREQ=SECONDLY;INTERVAL=1"],
    ids=["lowercase", "leading-space"],
)
def test_a_crafted_rule_cannot_keep_a_far_past_start(create, crafted_rule):
    started = datetime.now()

    runs = _runs(create(f"{FAR_PAST_START}\n{crafted_rule}"))

    assert started - timedelta(seconds=5) < runs[0] < started + timedelta(seconds=30), (
        f"first run {runs[0]}; a lowercase rule kept its year-2000 start and the server walked "
        "every second since then to find the next run"
    )
    assert _steps(runs) == {timedelta(seconds=1)}


def test_a_start_carrying_a_timezone_still_schedules(create):
    runs = _runs(create("DTSTART;TZID=America/New_York:20200101T090000\nRRULE:FREQ=DAILY"))

    assert _steps(runs) == {timedelta(days=1)}


def test_a_recent_sub_daily_start_carrying_a_timezone_still_schedules(create):
    recent = datetime.now() - timedelta(minutes=30)

    runs = _runs(
        create(f"DTSTART;TZID=America/New_York:{_local(recent)}\nRRULE:FREQ=MINUTELY;INTERVAL=5")
    )

    assert _steps(runs) == {timedelta(minutes=5)}


@pytest.mark.parametrize(
    "frequency, step",
    [
        ("SECONDLY", timedelta(seconds=1)),
        ("MINUTELY", timedelta(minutes=1)),
        ("HOURLY", timedelta(hours=1)),
    ],
)
def test_a_far_past_start_is_realigned_for_every_sub_daily_frequency(create, frequency, step):
    started = datetime.now()

    runs = _runs(create(f"{FAR_PAST_START}\nRRULE:FREQ={frequency}"))

    assert started - step < runs[0] <= datetime.now() + step
    assert _steps(runs) == {step}


def test_a_recent_start_is_honoured(create):
    start = datetime.now().replace(microsecond=0) - timedelta(minutes=10)

    runs = _runs(create(f"DTSTART:{_local(start)}\nRRULE:FREQ=MINUTELY;INTERVAL=5"))

    assert runs[0] == start + timedelta(minutes=15)


def test_a_rule_without_a_start_snaps_to_clock_boundaries(create):
    runs = _runs(create("RRULE:FREQ=MINUTELY;INTERVAL=5"))

    assert runs, "expected preview runs for a rule without a start"
    assert all(run.minute % 5 == 0 and run.second == 0 for run in runs), runs


def test_a_daily_rule_previews_five_runs(create):
    runs = _runs(create("RRULE:FREQ=DAILY"))

    assert len(runs) == 5
    assert _steps(runs) == {timedelta(days=1)}


@pytest.mark.parametrize(
    "rule",
    [
        "RRULE:FREQ=DAILY\nEXRULE:FREQ=WEEKLY",
        "RRULE:FREQ=DAILY\nRRULE:FREQ=WEEKLY",
        "RRULE:FREQ=MINUTELY;INTERVAL=0",
        "RRULE:FREQ=NEVERLY",
        "DTSTART:20200101T090000\nRRULE:FREQ=DAILY;COUNT=3",
    ],
    ids=["exrule", "two-rrules", "zero-interval", "unknown-frequency", "exhausted"],
)
def test_unsupported_and_exhausted_rules_are_refused(create, rule):
    assert create(rule).status_code == 400


def test_the_minimum_interval_measures_the_parsed_step(automations_instance, create):
    member = create_user(automations_instance)
    tomorrow = _local(datetime.now() + timedelta(days=1))

    assert create("RRULE:FREQ=MINUTELY;INTERVAL=5", member).status_code == 400
    assert create("RRULE:FREQ=DAILY", member).status_code == 200
    assert create(f"DTSTART:{tomorrow}\nRRULE:FREQ=DAILY;COUNT=1", member).status_code == 200


# Validation finds this rule's next two runs a day apart at once. Expanded from a 1971 start
# for a month in 2026, dateutil steps second by second through every 9 o'clock since then.
SLOW_TO_EXPAND = "RRULE:FREQ=SECONDLY;BYHOUR=9;BYMINUTE=0;BYSECOND=0"
LISTING_LIMIT = 30.0
PING_LIMIT = 5.0


def test_an_event_slow_to_expand_neither_stalls_the_calendar_nor_the_server(automations_instance):
    # last in the module: a server without the evaluation budget stays busy for minutes
    owner = create_user(automations_instance, role="admin")
    month_start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    with automations_instance.client(owner.token) as client:
        calendar_id = default_calendar_id(client)
        meeting = create_event(
            client,
            calendar_id,
            title="Harbour meeting",
            start_at=to_ns(month_start + timedelta(days=9, hours=10)),
            end_at=to_ns(month_start + timedelta(days=9, hours=11)),
            meta=NO_REMINDER,
        )
        assert meeting.status_code == 200, meeting.text
        slow = create_event(
            client,
            calendar_id,
            title="Every nine o'clock",
            start_at=to_ns(datetime(1971, 1, 1, 9, tzinfo=timezone.utc)),
            rrule=SLOW_TO_EXPAND,
            meta=NO_REMINDER,
        )
        assert slow.status_code == 200, slow.text

    listing: dict = {}

    def list_the_month() -> None:
        with automations_instance.client(owner.token) as client:
            client.timeout = LISTING_LIMIT
            try:
                listing["response"] = client.get(
                    "/api/v1/calendars/events",
                    params={
                        "start": month_start.isoformat(),
                        "end": (month_start + timedelta(days=30)).isoformat(),
                    },
                )
            except httpx.TimeoutException as error:
                listing["error"] = error

    loading = threading.Thread(target=list_the_month)
    loading.start()
    pings_during_listing = 0
    try:
        with automations_instance.client(owner.token) as client:
            client.timeout = PING_LIMIT
            while loading.is_alive():
                try:
                    pinged = client.get("/api/v1/calendars/")
                except httpx.TimeoutException:
                    pytest.fail(
                        f"while the calendar listed an event slow to expand, another request "
                        f"got no answer within {PING_LIMIT}s: the server was stalled"
                    )
                assert pinged.status_code == 200, pinged.text
                pings_during_listing += loading.is_alive()
    finally:
        loading.join(LISTING_LIMIT + 5)

    assert "error" not in listing, (
        f"the calendar never listed the month within {LISTING_LIMIT}s: {listing.get('error')!r}"
    )
    assert pings_during_listing, "no other request was answered while the month was listed"
    response = listing["response"]
    assert response.status_code == 200, response.text
    titles = [event["title"] for event in response.json()]
    assert "Harbour meeting" in titles, f"the month's other event is missing: {titles}"
