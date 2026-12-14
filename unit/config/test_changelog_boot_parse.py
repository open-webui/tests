"""Guard: every release heading in CHANGELOG.md must have the shape `open_webui.env` parses.

env.py keeps the file header and the five newest `## [` sections of CHANGELOG.md, renders them to
HTML with `markdown` and walks their h2 headings with BeautifulSoup, taking
`text.split(' - ')[0][1:-1]` as the version and `[1]` as the date. The parse is unguarded: a
heading among those five without the ` - <date>` half raises IndexError inside
`import open_webui.env`, which every backend module imports, so a release-note typo takes the
application down before it can log anything. A repeated version among them silently drops one
release from the "What's New" dialog, and anything around the brackets ends up in the version
key. Older headings never reach the parse.

The headings are found the way env.py walks them (h2 elements of the rendered markdown, so a
setext heading counts and a fenced one does not). This sweeps every heading of the file: the
integration and browser twins (integration/config/test_changelog_boot_parse.py) see only the
five newest, which is all env.py reads and /api/changelog serves.

Discriminates: passes on dev 40dfd56cc; a heading without its date fails the shape test, on the
newest heading and also on the sixth, with which the instance still boots and serves all five. A
repeated version fails the duplicate test and a decorated one the shape and version tests.
"""

from __future__ import annotations

from pathlib import Path

import markdown
import pytest
from bs4 import BeautifulSoup
from packaging.version import InvalidVersion, Version


@pytest.fixture(scope="module")
def release_headings(open_webui_backend: Path) -> list[str]:
    changelog = open_webui_backend.parent / "CHANGELOG.md"
    assert changelog.is_file(), f"no CHANGELOG.md at {changelog}; retarget at what env.py reads"
    html = markdown.markdown(changelog.read_text(encoding="utf-8"))
    headings = [h2.get_text().strip() for h2 in BeautifulSoup(html, "html.parser").find_all("h2")]
    assert headings, "CHANGELOG.md renders no h2 headings"
    return headings


def _version(heading: str) -> str:
    return heading.split(" - ")[0][1:-1]


def test_every_release_heading_carries_a_bracketed_version_and_a_date(release_headings):
    malformed = [
        heading
        for heading in release_headings
        if len(heading.split(" - ")) < 2
        or not heading.split(" - ")[0].startswith("[")
        or not heading.split(" - ")[0].endswith("]")
        or not heading.split(" - ")[1].strip()
    ]
    assert not malformed, (
        f"release headings open_webui.env cannot parse on import: {malformed}. "
        "Expected: ## [0.0.0] - YYYY-MM-DD"
    )


def test_every_version_is_a_version_number(release_headings):
    invalid = []
    for heading in release_headings:
        try:
            Version(_version(heading))
        except InvalidVersion:
            invalid.append(heading)
    assert not invalid, f"release headings whose bracketed part is not a version: {invalid}"


def test_no_version_is_released_twice(release_headings):
    versions = [_version(heading) for heading in release_headings]
    repeated = sorted({version for version in versions if versions.count(version) > 1})
    assert not repeated, f"versions with more than one heading, one of them dropped: {repeated}"
