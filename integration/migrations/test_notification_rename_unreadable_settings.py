"""Regression: the server did not start after an upgrade when an account had unreadable settings.

Issue open-webui#35544 (commit 1c59e41e5, migration `59d393357c0c`): releases v0.6.41 to v0.10.1
could save an account's settings serialized twice (#26403), so they are stored as a string and
never got repaired. The migration that renames the notification events read every account's
settings as an object, stopped on that account with `AttributeError: 'str' object has no
attribute 'get'` and the server never came up. Expected: the upgrade leaves settings it cannot
read as they are, the server starts, and readable settings still get their events renamed.

An older release's SQLite data (v0.13.4) is given one account with double-encoded settings and
one with notification targets on the old event names, then the checkout boots on it.
Discriminates: fails on dev 4f5773ed8 (the boot stops on the migration), passes with the
migration reading only settings that are objects.
"""

from __future__ import annotations

import json

import pytest

from harness.prepared_data import run_sql
from harness.upgraded_release import upgraded_release

pytestmark = [
    pytest.mark.regression,
    pytest.mark.slow,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.backend_invariant,
]

RELEASE = "v0.13.4-sqlite"
UNREADABLE = {"ui": {"theme": "light"}}
READABLE = {
    "ui": {"theme": "dark"},
    "notifications": {"targets": [{"events": ["chat.finished", "channel.message"]}]},
}


def _store_old_settings(release) -> None:
    accounts = release.manifest["accounts"]
    rows = [
        {"settings": json.dumps(json.dumps(UNREADABLE)), "account": accounts["carol"]["id"]},
        {"settings": json.dumps(READABLE), "account": accounts["bob"]["id"]},
    ]
    run_sql(
        release.database_url, 'UPDATE "user" SET settings = :settings WHERE id = :account', rows
    )


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory):
    with upgraded_release(
        RELEASE, tmp_path_factory.mktemp("rename-events"), prepare=_store_old_settings
    ) as running:
        yield running


def test_the_server_starts_and_the_other_accounts_sign_in(upgraded):
    answer = upgraded.sign_in("admin")

    assert answer.status_code == 200, (
        f"the server is unusable after the upgrade because one account has settings saved twice "
        f"(open-webui#35544): {answer.text}"
    )


def test_readable_settings_keep_their_values_and_get_the_new_event_names(upgraded):
    answer = upgraded.get("bob", "/api/v1/users/user/settings")

    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "ui": {"theme": "dark"},
        "notifications": {
            "targets": [{"events": ["chat.response_completed", "channel.message_posted"]}]
        },
    }, "settings next to an unreadable account were not upgraded as saved (open-webui#35544)"
