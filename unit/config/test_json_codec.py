"""The jiter codec's options and stdlib fallbacks.

`ENABLE_JITER` (on by default, replacing `ENABLE_ORJSON` in commit 2ce6e6c8f) selects `JiterCodec`,
which parses with `jiter.from_json` and keeps stdlib `json.dumps` for all serialization. Calls to
`loads` with extra arguments (`object_hook`, etc.) and inputs `jiter` rejects (non-`bytes` buffers
or invalid JSON) fall back to stdlib `json.loads`, so errors stay stdlib `json.JSONDecodeError`.

The integration twin pins what users see: a note's indented JSON (`indent`), a tag search over
data stored escaped (`ensure_ascii`), and the stream line reader's limit settings. This file keeps
the options no route passes to the codec (`sort_keys`, other `separators`, `object_hook`), the
`jiter.from_json` dispatch, and the stdlib fallbacks. The codec picks its implementation at import,
so it is probed in child interpreters rather than by re-executing the module here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.regression

PAYLOAD = {"b": [1, {"z": "é", "a": None}], "a": True}
OPTIONS = {
    "sort_keys": {"sort_keys": True},
    "separators": {"separators": (" | ", " -> ")},
    "indent_and_sort_keys": {"indent": 2, "sort_keys": True},
}

CODEC_PROBE = """
import ast, json, sys

sys.path.insert(0, sys.argv[1])
import jiter
from open_webui.utils.json_codec import JSONCodec

payload, options = ast.literal_eval(sys.argv[2])

jiter_calls = []
original_from_json = jiter.from_json

def spy_from_json(*args, **kwargs):
    jiter_calls.append(args)
    return original_from_json(*args, **kwargs)

jiter.from_json = spy_from_json
try:
    jiter_parsed = JSONCodec.loads('{"a": 1}')
finally:
    jiter.from_json = original_from_json

try:
    JSONCodec.loads("{bad")
    invalid_error = None
except Exception as exc:
    invalid_error = type(exc) is json.JSONDecodeError

print(json.dumps({
    "codec": JSONCodec.__name__,
    "dumps_is_stdlib": JSONCodec.dumps is json.dumps,
    "error_is_stdlib": JSONCodec.JSONDecodeError is json.JSONDecodeError,
    "with_options": {name: JSONCodec.dumps(payload, **kwargs) for name, kwargs in options.items()},
    "default_dumps": JSONCodec.dumps(payload),
    "jiter_called": len(jiter_calls) == 1,
    "jiter_parsed": jiter_parsed,
    "hooked": JSONCodec.loads('{"a": 1}', object_hook=lambda item: {**item, "hooked": True}),
    "bytearray_fallback": JSONCodec.loads(bytearray(b'{"a": 1}')),
    "invalid_raises_stdlib_error": invalid_error,
    "int_keys": JSONCodec.loads(JSONCodec.dumps({1: "int key"})),
    "with_default": JSONCodec.dumps({"x": {2, 1}}, default=sorted),
}))
"""

SELECT_PROBE = """
import sys

sys.path.insert(0, sys.argv[1])
from open_webui.utils.json_codec import JSONCodec

print(JSONCodec.__name__)
"""


def _selected_codec(open_webui_backend, enable_jiter: str | None) -> str:
    env = {key: value for key, value in os.environ.items() if key != "ENABLE_JITER"}
    if enable_jiter is not None:
        env["ENABLE_JITER"] = enable_jiter
    probed = subprocess.run(
        [sys.executable, "-c", SELECT_PROBE, str(open_webui_backend)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probed.returncode == 0, f"the codec selection probe failed:\n{probed.stderr[-3000:]}"
    return probed.stdout.splitlines()[-1]


@pytest.fixture(scope="module")
def jiter_codec(open_webui_backend) -> dict:
    """What the checkout's codec returns for each probe, with `ENABLE_JITER=true`."""
    probed = subprocess.run(
        [sys.executable, "-c", CODEC_PROBE, str(open_webui_backend), repr((PAYLOAD, OPTIONS))],
        env={**os.environ, "ENABLE_JITER": "true"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probed.returncode == 0, f"the codec probe failed:\n{probed.stderr[-3000:]}"
    results = json.loads(probed.stdout.splitlines()[-1])
    assert results["codec"] == "JiterCodec", (
        f"ENABLE_JITER=true selected {results['codec']}; retarget the probe at JiterCodec"
    )
    results["default_codec"] = _selected_codec(open_webui_backend, None)
    results["disabled_codec"] = _selected_codec(open_webui_backend, "false")
    return results


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_dumps_with_an_option_matches_stdlib(jiter_codec, name):
    expected = json.dumps(PAYLOAD, **OPTIONS[name])

    assert jiter_codec["with_options"][name] == expected, (
        f"JiterCodec.dumps ignored {OPTIONS[name]}: {jiter_codec['with_options'][name]!r}"
    )


def test_loads_honours_object_hook(jiter_codec):
    assert jiter_codec["hooked"] == {"a": 1, "hooked": True}


def test_dumps_without_options_uses_stdlib(jiter_codec):
    assert jiter_codec["dumps_is_stdlib"] is True
    assert jiter_codec["default_dumps"] == json.dumps(PAYLOAD)
    assert jiter_codec["int_keys"] == {"1": "int key"}
    assert jiter_codec["with_default"] == '{"x": [1, 2]}'


def test_loads_uses_jiter_and_falls_back_to_stdlib(jiter_codec):
    assert jiter_codec["default_codec"] == "JiterCodec"
    assert jiter_codec["disabled_codec"] == "json"
    assert jiter_codec["jiter_called"] is True
    assert jiter_codec["jiter_parsed"] == {"a": 1}
    assert jiter_codec["bytearray_fallback"] == {"a": 1}
    assert jiter_codec["error_is_stdlib"] is True
    assert jiter_codec["invalid_raises_stdlib_error"] is True
