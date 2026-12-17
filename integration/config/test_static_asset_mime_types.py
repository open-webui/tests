"""Regression: the frontend's scripts and WebAssembly were served as text/plain on Windows hosts.

Commit `d8133c905` (PR #29139, issue #29133, open-webui 0.11.2). `main.py` only registered
`text/javascript` for `.js`, and only when a frontend build existed. Windows hosts carry registry
entries that `mimetypes` reads at init, so `.js`, `.mjs` and `.wasm` came back as whatever the
host said (commonly `text/plain`), and the browser refuses a module script or a WebAssembly
stream of that type: the code interpreter never loaded Pyodide, and the app's own scripts were
at stake the same way. The fix registers all three at import, over whatever the host supplied.

The instance here boots on a host table that says `text/plain` for all three
(`harness.host_mime_types`) and serves the built frontend; every script, module and WebAssembly
file in the build is fetched from it.

The browser twin, e2e/config/test_static_asset_mime_types.py, loads the app on the same kind of
instance.

The fonts bundled under `assets/fonts/` had no cache header, so the browser fetched them again on
every load. Since 376b1c4176 (PR #36644) they come with `Cache-Control: public, max-age=604800` and
answer a reload with their ETag with 304, while the app page stays `no-cache` and the hashed
`_app/immutable/` files keep their year. That test runs on the shared instance.

Discriminates: passes on bbfa876af, fails with the three `mimetypes.add_type` calls removed from
`main.py` (the host's text/plain is what gets served). The control, the ordinary asset and the
cross-origin tests pass on both. The font test fails on dev with 376b1c4176 reverted (the fonts
come with no Cache-Control).
"""

from __future__ import annotations

import httpx
import pytest

from harness.host_mime_types import CONTROL_EXTENSION, CONTROL_TYPE, mistyped_host_env
from harness.instance import resolve_backend, resolve_frontend_build

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

BROWSER_SAFE_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
}
ORDINARY_TYPES = {".css": "text/css", ".png": "image/png", ".json": "application/json"}


@pytest.fixture(scope="module")
def build():
    backend = resolve_backend()
    found = resolve_frontend_build(backend) if backend else None
    if found is None:
        pytest.skip(
            "no built frontend (run `npm run build` in the checkout or set OPEN_WEBUI_BUILD_DIR)"
        )
    return found


@pytest.fixture(scope="module")
def mistyped_host(instance_with, tmp_path_factory, build):
    return instance_with(mistyped_host_env(tmp_path_factory.mktemp("mistyped-host")))


def _assets(build, suffix: str) -> list[str]:
    found = sorted(path for path in build.rglob(f"*{suffix}") if path.is_file())
    assert found, f"the build holds no {suffix} file; retarget this test"
    return ["/" + path.relative_to(build).as_posix() for path in found]


def _served_type(instance, path: str) -> str:
    with instance.client() as client:
        served = client.get(path)
    assert served.status_code == 200, f"{path}: HTTP {served.status_code}"
    return served.headers.get("content-type", "").split(";")[0].strip()


def test_the_host_table_is_live_on_this_instance(mistyped_host):
    """Control: without this the tests below would prove nothing."""
    probe = mistyped_host.data_dir.parent / "static" / f"probe{CONTROL_EXTENSION}"
    probe.write_bytes(b"x")

    assert _served_type(mistyped_host, f"/static/{probe.name}") == CONTROL_TYPE


@pytest.mark.parametrize("suffix", sorted(BROWSER_SAFE_TYPES))
def test_scripts_and_webassembly_are_served_with_the_browser_safe_type(
    mistyped_host, build, suffix
):
    wrong = {
        path: served
        for path in _assets(build, suffix)
        if (served := _served_type(mistyped_host, path)) != BROWSER_SAFE_TYPES[suffix]
    }

    assert wrong == {}, (
        f"{suffix} files were served with the host registry's type, which the browser refuses, "
        f"so the app's modules and the code interpreter never load (#29133): {wrong}"
    )


@pytest.mark.parametrize("suffix", sorted(ORDINARY_TYPES))
def test_ordinary_assets_keep_their_type(mistyped_host, build, suffix):
    path = _assets(build, suffix)[0]

    assert _served_type(mistyped_host, path) == ORDINARY_TYPES[suffix]


FONT_SUFFIXES = (".woff2", ".woff", ".ttf", ".otf")
ONE_WEEK = {"public", "max-age=604800"}
ONE_YEAR_IMMUTABLE = {"public", "max-age=31536000", "immutable"}


def _cache_directives(response: httpx.Response) -> set[str]:
    return {part.strip() for part in response.headers.get("cache-control", "").split(",")}


def _built(build, folder: str, suffixes: tuple[str, ...]) -> list[str]:
    found = sorted(
        path for path in (build / folder).rglob("*") if path.suffix in suffixes and path.is_file()
    )
    assert found, f"the build holds no {suffixes} file under {folder}/; retarget this test"
    return ["/" + path.relative_to(build).as_posix() for path in found]


def test_bundled_fonts_are_cached_for_a_week_and_hashed_files_for_a_year(instance, build):
    # fonts load before sign-in, so a signed-out browser fetches them
    with httpx.Client(base_url=instance.base_url, timeout=30.0) as browser:
        for path in _built(build, "assets/fonts", FONT_SUFFIXES):
            served = browser.get(path)
            assert served.status_code == 200, f"{path}: HTTP {served.status_code}"
            assert _cache_directives(served) == ONE_WEEK, (
                f"{path} came with Cache-Control {served.headers.get('cache-control')!r}, so "
                "the browser fetches the font again on every load"
            )
            reloaded = browser.get(path, headers={"If-None-Match": served.headers["etag"]})
            assert reloaded.status_code == 304 and reloaded.content == b"", (
                f"{path} reloaded with its ETag got HTTP {reloaded.status_code} instead of 304"
            )

        page = browser.get("/")
        assert page.status_code == 200, page.text
        assert _cache_directives(page) == {"no-cache"}, (
            f"the app page came with Cache-Control {page.headers.get('cache-control')!r}, so "
            "after an update the browser can load chunks of the old build"
        )
        hashed_font = _built(build, "_app/immutable", FONT_SUFFIXES)[0]
        hashed_script = _built(build, "_app/immutable", (".js",))[0]
        for path in (hashed_font, hashed_script):
            served = browser.get(path)
            assert served.status_code == 200, f"{path}: HTTP {served.status_code}"
            assert _cache_directives(served) == ONE_YEAR_IMMUTABLE, (
                f"{path} never changes under its name but came with Cache-Control "
                f"{served.headers.get('cache-control')!r}"
            )


def test_pyodide_assets_still_allow_cross_origin_loading(mistyped_host, build):
    pyodide_files = sorted(path for path in (build / "pyodide").glob("*") if path.is_file())
    if not pyodide_files:
        pytest.skip("the build carries no pyodide/ directory")

    with mistyped_host.client() as client:
        served = client.get(f"/pyodide/{pyodide_files[0].name}")

    assert served.status_code == 200
    assert served.headers.get("access-control-allow-origin") == "*"
