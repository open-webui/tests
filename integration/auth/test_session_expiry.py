"""Journey: Browser Session Max Age decides how long a browser stays signed in.

The admin's Browser Session Max Age (Admin Settings > Authentication, formerly JWT Expiration;
`BROWSER_SESSION_MAX_AGE`, falling back to `JWT_EXPIRES_IN`) is fixed when a browser signs in: the
refresh cookie lasts that long, the access cookie never past it, and once it passes the session is
refused and cannot renew. A renewal never moves that end, and changing the setting leaves sessions
already issued as they were. `-1` and `0` used to mean a session never ends; they now mean the
session lasts `SESSION_MAX_AGE` (90 days by default). A duration the server cannot read is refused
with 422 and a message, and the saved one stays; the admin page still takes the old field name. A
new access token lasts `ACCESS_TOKEN_MAX_AGE` (15 minutes by default) for browsers and scripts
alike, and while the session lasts a renewal hands out a new one; a value the server cannot read,
or one under a second, stops it from starting. Changed on dev in 21f0758916, 6130c9120e,
5f256cff68, c56c821b6a and a17ba0efa2 (v0.14.2).

A browser drops a cookie once its Max-Age runs out, so whether the server still takes a session
is asked with the cookie the browser held, sent on its own.

Discriminates: on dev 0ef83a7345, each of these edits in a backend copy turns its test red:
browser sign-ins that ignore Browser Session Max Age (max age), `-1` and `0` lasting forever
(minus-one), dropping the duration check on save (unreadable), dropping the old field name
(admin page), a renewal that reads the setting again (keeps the end), a renewal that adds a
minute (never moves), dropping or swapping the `JWT_EXPIRES_IN` fallback (environment), access
tokens lasting twice `ACCESS_TOKEN_MAX_AGE` (access tokens) and no 1-second floor (boot).
"""

from __future__ import annotations

import time
import uuid
from http.cookies import SimpleCookie

import httpx
import pytest

from harness.actors import create_user
from harness.mfa import new_address
from harness.prepared_data import boot_until_settled

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
SIGN_IN = "/api/v1/auths/signin"
RENEW = "/api/v1/auths/sessions/refresh/browser"
OWN_SESSION = "/api/v1/auths/"
NINETY_DAYS = 90 * 24 * 3600


def save_session_length(admin, duration: str, field: str = "BROWSER_SESSION_MAX_AGE"):
    """Save the Authentication settings with the max age under `field`, its old name or its new
    one, as the admin page of that release sends it."""
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        form = {
            name: value
            for name, value in current.json().items()
            if name not in ("BROWSER_SESSION_MAX_AGE", "JWT_EXPIRES_IN")
        }
        return client.post(ADMIN_CONFIG, json={**form, field: duration})


def saved_session_length(admin) -> str:
    with admin.client() as client:
        return client.get(ADMIN_CONFIG).json()["BROWSER_SESSION_MAX_AGE"]


class Browser:
    """A browser on an address of its own, sending its page's `Origin` and keeping cookies."""

    def __init__(self, instance):
        self.instance = instance
        self.http = httpx.Client(
            base_url=instance.base_url,
            headers={"Origin": instance.base_url, "X-Forwarded-For": new_address()},
            timeout=60.0,
        )

    def sign_in(self, account) -> httpx.Response:
        answer = self.http.post(
            SIGN_IN, json={"email": account.email, "password": account.password}
        )
        assert answer.status_code == 200, f"the browser sign-in failed: {answer.text}"
        return answer

    def status(self) -> int:
        return self.http.get(OWN_SESSION).status_code

    def renew(self) -> httpx.Response:
        return self.http.post(RENEW, json={"request_id": str(uuid.uuid4())})

    def cookie(self, name: str) -> str | None:
        return next((entry.value for entry in self.http.cookies.jar if entry.name == name), None)


@pytest.fixture
def browsers():
    opened: list[Browser] = []

    def open_browser(instance) -> Browser:
        opened.append(Browser(instance))
        return opened[-1]

    yield open_browser
    for browser in opened:
        browser.http.close()


def cookie_lifetimes(answer: httpx.Response) -> dict[str, int]:
    """How many seconds each cookie the answer sets lasts, by name."""
    parsed = SimpleCookie()
    for header in answer.headers.get_list("set-cookie"):
        parsed.load(header)
    return {name: int(cookie["max-age"]) for name, cookie in parsed.items() if cookie["max-age"]}


def status_with_access_cookie(instance, access: str) -> int:
    with httpx.Client(
        base_url=instance.base_url,
        cookies={"token": access},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    ) as browser:
        return browser.get(OWN_SESSION).status_code


def renewal_with_refresh_cookie(instance, refresh: str) -> httpx.Response:
    with httpx.Client(
        base_url=instance.base_url,
        cookies={"refresh_token": refresh},
        headers={"Origin": instance.base_url, "X-Forwarded-For": new_address()},
        timeout=60.0,
    ) as browser:
        return browser.post(RENEW, json={"request_id": str(uuid.uuid4())})


def refused_within(instance, access: str, within: float) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if status_with_access_cookie(instance, access) == 401:
            return True
        time.sleep(0.25)
    return False


@pytest.fixture
def session_length(admin, preserve):
    preserve("admin_config")

    def save(duration: str, field: str = "BROWSER_SESSION_MAX_AGE") -> httpx.Response:
        saved = save_session_length(admin, duration, field)
        assert saved.status_code == 200, saved.text
        return saved

    return save


def test_a_browser_session_ends_at_its_max_age(instance, make_user, browsers, session_length):
    account = make_user()
    session_length("3s")
    browser = browsers(instance)

    signed_in_at = time.time()
    answer = browser.sign_in(account)
    access, refresh = browser.cookie("token"), browser.cookie("refresh_token")

    lifetimes = cookie_lifetimes(answer)
    assert 1 <= lifetimes["refresh_token"] <= 3, lifetimes
    assert lifetimes["token"] <= lifetimes["refresh_token"], lifetimes
    assert 1 <= answer.json()["expires_at"] - signed_in_at <= 5, answer.json()
    assert browser.status() == 200
    assert refused_within(instance, access, within=10), "the session answers past its max age"
    assert time.time() >= answer.json()["expires_at"]
    late = renewal_with_refresh_cookie(instance, refresh)
    assert late.status_code == 401, f"a session past its max age renewed: {late.text}"


@pytest.mark.parametrize("duration", ["-1", "0"])
def test_minus_one_and_zero_mean_the_session_max_age(
    instance, make_user, browsers, session_length, duration
):
    account = make_user()
    session_length(duration)

    answer = browsers(instance).sign_in(account)

    refresh_lifetime = cookie_lifetimes(answer)["refresh_token"]
    assert abs(refresh_lifetime - NINETY_DAYS) <= 120, (
        f"with {duration} a browser session lasts {refresh_lifetime}s, not 90 days"
    )
    assert answer.json()["expires_at"] <= time.time() + 15 * 60 + 5


def test_an_unreadable_duration_is_refused_with_a_message(admin, session_length):
    session_length("2h")

    unreadable = save_session_length(admin, "soon")
    too_short = save_session_length(admin, "0s")

    assert unreadable.status_code == 422, unreadable.text
    assert "duration" in unreadable.json()["detail"], unreadable.json()
    assert too_short.status_code == 422, too_short.text
    assert "1 second" in too_short.json()["detail"], too_short.json()
    assert saved_session_length(admin) == "2h"


def test_the_admin_page_still_takes_the_old_field_name(admin, session_length):
    session_length("2h")

    session_length("5h", field="JWT_EXPIRES_IN")

    assert saved_session_length(admin) == "5h"


def test_a_session_keeps_the_end_it_was_issued_with(instance, make_user, browsers, session_length):
    account = make_user()
    session_length("1h")
    earlier = browsers(instance)
    earlier.sign_in(account)

    session_length("2s")
    later = browsers(instance)
    later.sign_in(account)

    assert refused_within(instance, later.cookie("token"), within=10), (
        "a session signed in after the change lasts on"
    )
    assert earlier.status() == 200, "shortening the max age ended a session issued before"
    renewed = earlier.renew()
    assert renewed.status_code == 200, renewed.text
    assert abs(cookie_lifetimes(renewed)["refresh_token"] - 3600) <= 120


def test_a_renewal_never_moves_the_end(instance, make_user, browsers, session_length):
    account = make_user()
    session_length("5s")
    browser = browsers(instance)
    answer = browser.sign_in(account)
    session_end = time.time() + cookie_lifetimes(answer)["refresh_token"]

    renewed = browser.renew()
    access, refresh = browser.cookie("token"), browser.cookie("refresh_token")

    assert renewed.status_code == 200, renewed.text
    assert renewed.json()["expires_at"] <= session_end + 1, (
        "the renewed access outlives the session"
    )
    assert time.time() + cookie_lifetimes(renewed)["refresh_token"] <= session_end + 1, (
        "the renewal pushed the session's end back"
    )
    assert refused_within(instance, access, within=10)
    assert time.time() >= session_end - 1
    assert renewal_with_refresh_cookie(instance, refresh).status_code == 401


# --------------------------------------------------------------------------- set by the environment

OLD_NAME = {"JWT_EXPIRES_IN": "3h", "ACCESS_TOKEN_MAX_AGE": "10s"}
BOTH_NAMES = {"BROWSER_SESSION_MAX_AGE": "2h", "JWT_EXPIRES_IN": "3h"}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("env", "seconds"), [(OLD_NAME, 3 * 3600), (BOTH_NAMES, 2 * 3600)], ids=["old-name", "both"]
)
def test_the_environment_sets_the_browser_session_max_age(instance_with, browsers, env, seconds):
    launched = instance_with(env)

    answer = browsers(launched).sign_in(create_user(launched))

    assert abs(cookie_lifetimes(answer)["refresh_token"] - seconds) <= 120, (
        f"with {env} a browser session lasts {cookie_lifetimes(answer)['refresh_token']}s"
    )


@pytest.mark.slow
def test_access_tokens_last_the_access_token_max_age_and_renew_within_the_session(
    instance_with, browsers
):
    launched = instance_with(OLD_NAME)
    account = create_user(launched)
    browser = browsers(launched)

    answer = browser.sign_in(account)
    script = httpx.post(
        f"{launched.base_url}{SIGN_IN}",
        json={"email": account.email, "password": account.password},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )

    assert 5 <= cookie_lifetimes(answer)["token"] <= 10, cookie_lifetimes(answer)
    assert script.status_code == 200, script.text
    assert script.json()["expires_at"] <= time.time() + 10, script.json()
    assert refused_within(launched, browser.cookie("token"), within=20), (
        "the access cookie outlived ACCESS_TOKEN_MAX_AGE"
    )
    time.sleep(max(0.0, script.json()["expires_at"] + 1 - time.time()))
    with launched.client(script.json()["token"]) as client:
        assert client.get(OWN_SESSION).status_code == 401, "the script token outlived its age"
    renewed = browser.renew()
    assert renewed.status_code == 200, f"the session did not renew: {renewed.text}"
    assert 5 <= cookie_lifetimes(renewed)["token"] <= 10, cookie_lifetimes(renewed)
    assert browser.status() == 200


@pytest.mark.slow
@pytest.mark.parametrize("value", ["soon", "500ms"], ids=["unreadable", "under-a-second"])
def test_an_access_token_max_age_the_server_cannot_use_stops_it_from_starting(tmp_path, value):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    outcome = boot_until_settled(data_dir, settings={"ACCESS_TOKEN_MAX_AGE": value})

    assert not outcome.healthy, f"the server started with ACCESS_TOKEN_MAX_AGE={value}"
    assert outcome.exit_code not in (None, 0), outcome.exit_code
    assert "ACCESS_TOKEN_MAX_AGE" in outcome.log, outcome.log[-3000:]
