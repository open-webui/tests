"""Guard: the "What's New" notes are the five newest releases of CHANGELOG.md, one entry each.

`open_webui.env` keeps only the five newest `## [version] - date` sections of CHANGELOG.md at
import and turns each heading into an entry, taking the bracketed part as the version and the
rest as the date, and /api/changelog serves those five to the dialog, signed in or not. A
repeated version among them merges two releases and leaves the dialog one release short,
anything around the brackets ends up in the version the dialog shows and a heading without its
date stops the instance from booting.

Twin of unit/config/test_changelog_boot_parse.py; its sweep over every heading of the file, most
of which the instance never reads, stays there.

Discriminates: passes on dev 40dfd56cc; in a backend copy whose CHANGELOG.md repeats the second
heading the first test fails (four releases served, 0.13.5 once), with the newest one written as
`## [0.14.0] (hotfix) - 2026-12-07` the first two fail (the served version reads
`0.14.0] (hotfix`), and with the date dropped from the newest heading the instance exits during
boot.
"""

from __future__ import annotations

import re

import httpx
import pytest
from packaging.version import Version

from harness.instance import resolve_backend

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

RELEASE_HEADING = re.compile(r"^## (?P<heading>.+)$", re.MULTILINE)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SERVED_RELEASES = 5


def newest_release_headings(count: int = SERVED_RELEASES) -> list[tuple[str, str]]:
    """The (version, date) pairs of the file's newest headings, read the way a person reads them."""
    backend = resolve_backend()
    candidates = [backend.parent / "CHANGELOG.md", backend / "open_webui" / "CHANGELOG.md"]
    source = next(path for path in candidates if path.is_file()).read_text(encoding="utf-8")
    releases = []
    for match in list(RELEASE_HEADING.finditer(source))[:count]:
        bracketed, _, date = match["heading"].partition(" - ")
        releases.append((bracketed.strip().removeprefix("[").removesuffix("]"), date.strip()))
    return releases


@pytest.fixture(scope="module")
def served(instance) -> dict:
    with httpx.Client(base_url=instance.base_url, timeout=60.0) as signed_out:
        changelog = signed_out.get("/api/changelog")
    assert changelog.status_code == 200, changelog.text
    releases = changelog.json()
    assert releases, "/api/changelog served no releases"
    return releases


def test_the_dialog_is_served_the_five_newest_releases(served):
    releases = newest_release_headings()

    assert [(version, entry["date"]) for version, entry in served.items()] == releases


def test_every_served_release_is_a_dated_version_number(served):
    for version, entry in served.items():
        assert str(Version(version)) == version, f"{version!r} is not a plain version number"
        assert DATE.match(entry["date"]), f"{version} is dated {entry['date']!r}"


def test_every_served_release_carries_its_notes(served):
    empty = [
        version
        for version, entry in served.items()
        if not any(isinstance(items, list) and items for items in entry.values())
    ]
    assert not empty, f"releases served without any notes: {empty}"
