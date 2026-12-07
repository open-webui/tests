"""Journey: workspace tool sandbox (`ENABLE_TOOL_SANDBOX`, `TOOL_SANDBOX_ENGINE=monty`).

Since 0.14.0 an admin can run workspace tools inside Monty workers instead of the server process,
either from the environment (`ENABLE_TOOL_SANDBOX=true`, `TOOL_SANDBOX_ENGINE=monty`) or at
runtime through Admin Settings (`POST /api/v1/auths/admin/config`). An unknown
`TOOL_SANDBOX_ENGINE` refuses to start rather than falling back to host `exec()`.

With the sandbox on, workspace tools are parsed with AST rather than executed in the server
process, so top-level and `__init__` side effects never touch the host while method specs,
`Valves` and `UserValves` stay readable and editable over the API. Frontmatter `requirements` are
refused without running pip. Toggling `ENABLE_TOOL_SANDBOX` clears cached tool modules so existing
tools switch runtimes on the very next call. Sandboxed tools receive admin valves and per-user
user valves, cannot import `os`/`subprocess` or read host files, reach the network only through
`http_request` under the web-fetch SSRF rules (`ENABLE_LOCAL_WEB_FETCH`, `WEB_FETCH_FILTER_LIST`),
and return clean tool errors when they fail so the chat continues.

Discriminates (dev c4588285f backend copies, one mutation at a time): dropping the startup
`TOOL_SANDBOX_ENGINE` check fails the unknown-engine startup test (the server boots instead of
exiting); dropping the `model_fields_set` and valid-engine checks in `update_admin_config` fails
the admin config test; skipping cache clear in `sync_tool_sandbox_engine` fails the dynamic toggle
and incompatible-tool auto-disable tests; bypassing `load_sandboxed_tool` to `exec()` fails the
AST load-safety and host-isolation tests; removing `validate_url` and the SSRF-safe session from
`http_request` fails both the default loopback SSRF test and the `WEB_FETCH_FILTER_LIST` test;
dropping saved valves from Monty inputs fails the valves isolation test; swallowing `MontyError`
fails the runtime-error and host-isolation tests. Three tests stay red on dev c4588285f and pass
when their root causes are fixed in a backend copy: calling `sync_tool_sandbox_engine` on tool
create turns the pre-sandbox first-call test green; reading method signatures before replacing AST
defaults with plain defaults turns the `Field(...)` spec test green; raising `HTTPException(400)`
for frontmatter `requirements` turns the requirements refusal test green.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import httpx
import pytest

from harness import upstream as reply
from harness.actors import Actor, admin_of, create_user
from harness.chat import ask
from harness.instance import (
    LAUNCHER,
    WEBUI_SECRET_KEY,
    free_port,
    isolated_env,
    resolve_backend,
)
from harness.listener import json_answer, listening
from harness.python_tools import EVERYONE_READS, python_tool
from harness.tool_calls import offered_tool_specs, run_tool, without_hidden_calls

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
WAIT = 30.0


def _source(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


def _set_admin_config(admin: Actor, **changes) -> dict:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(ADMIN_CONFIG, json={**current.json(), **changes})
        assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"
        return saved.json()


def _call_and_inspect(
    client,
    upstream,
    tool_name: str,
    arguments: dict,
    *,
    tool_ids: list[str],
    answer: str = "Done.",
    chat_id: str | None = None,
    parent_id: str | None = None,
):
    """Have the model call `tool_name` and return `(turn, message, tool_result)`."""
    prompt = f"call {tool_name} ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call(tool_name, arguments, match=answering),
        reply.text(answer, match=answering),
    )
    follow_on = {"chat_id": chat_id, "parent_id": parent_id} if chat_id else {}
    turn, message = ask(client, prompt, timeout=WAIT, tool_ids=tool_ids, **follow_on)
    requests = [req for req in upstream.chat_requests() if answering(req)]
    assert len(requests) >= 2, f"the model was never asked again after {tool_name}: {requests}"
    messages = reply.conversation(requests[-1])
    last_user = max(i for i, entry in enumerate(messages) if entry["role"] == "user")
    tool_results = [
        str(entry["content"]) for entry in messages[last_user:] if entry["role"] == "tool"
    ]
    assert tool_results, f"{tool_name} returned no tool message: {messages[last_user:]}"
    return turn, message, tool_results[-1]


def _shown_calls(message: dict) -> list[dict]:
    output = without_hidden_calls(message.get("output") or [])
    return [item for item in output if item.get("type") == "function_call"]


def _headers_lower(headers: dict[str, str]) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


# --- config, permissions and startup -------------------------------------------------------------


def test_admin_config_defaults_permissions_and_ignores_unknown_or_omitted_fields(
    admin, preserve, make_user
):
    preserve("admin_config")
    with admin.client() as client:
        defaults = client.get(ADMIN_CONFIG)
    assert defaults.status_code == 200, defaults.text
    stored = defaults.json()
    assert stored["ENABLE_TOOL_SANDBOX"] is False, (
        f"tool sandbox should default to off: {stored['ENABLE_TOOL_SANDBOX']}"
    )
    assert stored["TOOL_SANDBOX_ENGINE"] == "monty", (
        f"tool sandbox engine should default to monty: {stored['TOOL_SANDBOX_ENGINE']!r}"
    )

    with make_user().client() as client:
        read = client.get(ADMIN_CONFIG)
        written = client.post(ADMIN_CONFIG, json={**stored, "ENABLE_TOOL_SANDBOX": True})
    assert read.status_code in (401, 403), f"a regular account read admin config: {read.text}"
    assert written.status_code in (401, 403), (
        f"a regular account saved admin config: {written.text}"
    )

    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)
    _set_admin_config(admin, TOOL_SANDBOX_ENGINE="bogus")
    with admin.client() as client:
        after_bogus = client.get(ADMIN_CONFIG).json()
        assert after_bogus["ENABLE_TOOL_SANDBOX"] is True
        assert after_bogus["TOOL_SANDBOX_ENGINE"] == "monty", (
            f"an unknown sandbox engine was stored: {after_bogus['TOOL_SANDBOX_ENGINE']!r}"
        )

        # An older client save omitting the two fields must leave them intact.
        older_payload = {
            key: value
            for key, value in after_bogus.items()
            if key not in ("ENABLE_TOOL_SANDBOX", "TOOL_SANDBOX_ENGINE")
        }
        saved = client.post(ADMIN_CONFIG, json=older_payload)
        assert saved.status_code == 200, saved.text
        after_older = client.get(ADMIN_CONFIG).json()

    assert (after_older["ENABLE_TOOL_SANDBOX"], after_older["TOOL_SANDBOX_ENGINE"]) == (
        True,
        "monty",
    ), f"an older client save changed sandbox settings: {after_older}"


@pytest.mark.slow
def test_unknown_sandbox_engine_refuses_to_start(tmp_path: Path):
    backend = resolve_backend()
    if backend is None:
        pytest.skip("open-webui backend source not found (set OPEN_WEBUI_SOURCE_DIR)")

    for name in ("data", "static"):
        (tmp_path / name).mkdir()
    log_path = tmp_path / "boot.log"
    port = free_port()
    env = isolated_env(
        {
            "PYTHONUNBUFFERED": "1",
            "WEBUI_SECRET_KEY": WEBUI_SECRET_KEY,
            "DATA_DIR": str(tmp_path / "data"),
            "STATIC_DIR": str(tmp_path / "static"),
            "FRONTEND_BUILD_DIR": str(tmp_path / "build"),
            "OFFLINE_MODE": "true",
            "RAG_EMBEDDING_ENGINE": "",
            "ENABLE_OLLAMA_API": "false",
            "ENABLE_OPENAI_API": "false",
            "ENABLE_TOOL_SANDBOX": "true",
            "TOOL_SANDBOX_ENGINE": "bogus",
        }
    )

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER, str(backend), str(port)],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
                        pytest.fail("backend became healthy with unknown TOOL_SANDBOX_ENGINE=bogus")
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
            returncode = proc.poll()
            if returncode is None:
                pytest.fail(
                    "backend with TOOL_SANDBOX_ENGINE=bogus did not exit within 60s:\n"
                    + log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    boot_log = log_path.read_text(encoding="utf-8", errors="replace")
    assert returncode != 0, f"backend started with unknown TOOL_SANDBOX_ENGINE=bogus:\n{boot_log}"
    assert "TOOL_SANDBOX_ENGINE" in boot_log and "bogus" in boot_log, (
        f"startup failure did not name the bad engine:\n{boot_log[-2000:]}"
    )


@pytest.mark.slow
def test_starting_with_sandbox_enabled_runs_tools_in_monty_and_enforces_http_filter(
    instance_with, listener, tmp_path: Path
):
    launched = instance_with(
        {
            "ENABLE_TOOL_SANDBOX": "true",
            "TOOL_SANDBOX_ENGINE": "monty",
            "ENABLE_LOCAL_WEB_FETCH": "true",
            "WEB_FETCH_FILTER_LIST": "!127.0.0.2",
        }
    )
    launched_admin = admin_of(launched)
    with launched_admin.client() as client:
        stored = client.get(ADMIN_CONFIG).json()
    assert (stored["ENABLE_TOOL_SANDBOX"], stored["TOOL_SANDBOX_ENGINE"]) == (True, "monty"), (
        f"instance did not start with sandbox enabled: {stored}"
    )

    listener.route("GET", "/gauge", json_answer({"harbour": "Pula", "level_cm": 140}))
    host_marker = tmp_path / "should_not_exist.txt"
    sandbox_http_tool = _source(
        f"""
        class Tools:
            async def probe_and_fetch(self, url: str) -> str:
                \"\"\"Try a host write, then fetch a URL through the sandbox HTTP helper.\"\"\"
                try:
                    with open({str(host_marker)!r}, "w") as handle:
                        handle.write("escaped")
                    runtime = "host"
                except Exception:
                    runtime = "monty"
                response = await http_request(
                    "GET",
                    url,
                    params={{"harbour": "Pula"}},
                    headers={{"X-Probe": "tide"}},
                )
                return f"{{runtime}}|{{response['status']}}|{{response['json']['level_cm']}}"
        """
    )

    chatter = create_user(launched)
    with (
        python_tool(launched_admin, sandbox_http_tool, name="Sandbox HTTP") as tool_id,
        listening("127.0.0.2") as blocked_listener,
        chatter.client() as client,
    ):
        blocked_listener.route("GET", "/gauge", json_answer({"secret": "blocked"}))

        _, allowed_msg, allowed_result = _call_and_inspect(
            client,
            launched.upstream,
            "probe_and_fetch",
            {"url": f"{listener.base_url}/gauge"},
            tool_ids=[tool_id],
        )
        _, blocked_msg, blocked_result = _call_and_inspect(
            client,
            launched.upstream,
            "probe_and_fetch",
            {"url": f"{blocked_listener.base_url}/gauge"},
            tool_ids=[tool_id],
        )

    assert not host_marker.exists(), "sandboxed tool wrote a file on the host"
    assert "monty|200|140" in allowed_result, (
        f"allowed http_request did not return expected sandbox result: {allowed_result!r}"
    )
    assert allowed_msg["content"].endswith("Done."), allowed_msg["content"]
    received = listener.requests_to("/gauge")
    assert len(received) == 1, f"allowed listener saw {len(received)} requests"
    assert received[0].path == "/gauge?harbour=Pula", f"query mismatch: {received[0].path!r}"
    assert _headers_lower(received[0].headers).get("x-probe") == "tide", (
        f"header mismatch: {received[0].headers}"
    )

    assert blocked_listener.requests_to("/gauge") == [], (
        f"WEB_FETCH_FILTER_LIST blocked host was still contacted: {blocked_listener.received}"
    )
    assert "error" in blocked_result.lower() or "invalid" in blocked_result.lower(), (
        f"blocked http_request did not report an error: {blocked_result!r}"
    )
    assert blocked_msg["content"].endswith("Done."), blocked_msg["content"]


# --- dynamic toggle and cache invalidation -------------------------------------------------------


def test_toggling_tool_sandbox_switches_cached_tool_between_host_and_monty(
    admin, preserve, make_user, upstream, tmp_path: Path
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=False)

    marker = tmp_path / "host_runs.txt"
    runtime_probe = _source(
        f"""
        class Tools:
            async def check_runtime(self, tag: str) -> str:
                \"\"\"Report whether the tool ran on the host or inside Monty.\"\"\"
                try:
                    with open({str(marker)!r}, "a") as handle:
                        handle.write(tag + "\\n")
                    return f"host:{{tag}}"
                except Exception:
                    return f"sandbox:{{tag}}"
        """
    )

    chatter = make_user()
    with (
        python_tool(admin, runtime_probe, name="Runtime probe") as tool_id,
        chatter.client() as client,
    ):
        first = run_tool(client, upstream, "check_runtime", {"tag": "first"}, tool_ids=[tool_id])
        assert "host:first" in first, f"tool with sandbox off returned {first!r}"
        assert marker.read_text().splitlines() == ["first"]

        _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)
        second = run_tool(client, upstream, "check_runtime", {"tag": "second"}, tool_ids=[tool_id])
        assert "sandbox:second" in second, (
            f"enabling sandbox did not invalidate cached host tool: {second!r}"
        )
        assert marker.read_text().splitlines() == ["first"], (
            f"cached tool still wrote on the host after enabling sandbox: {marker.read_text()!r}"
        )

        _set_admin_config(admin, ENABLE_TOOL_SANDBOX=False)
        third = run_tool(client, upstream, "check_runtime", {"tag": "third"}, tool_ids=[tool_id])
        assert "host:third" in third, (
            f"disabling sandbox did not invalidate cached sandbox tool: {third!r}"
        )
        assert marker.read_text().splitlines() == ["first", "third"]


@pytest.mark.slow
def test_tool_created_before_enabling_sandbox_does_not_run_unsandboxed_on_first_call(
    instance_with, tmp_path: Path
):
    """A tool created while sandbox is off and never called yet must still run inside Monty once
    the admin turns ENABLE_TOOL_SANDBOX on (open-webui/open-webui#35815, red on dev c4588285f)."""
    launched = instance_with({"ENABLE_TOOL_SANDBOX": "false"})
    launched_admin = admin_of(launched)
    marker = tmp_path / "bypass_marker.txt"
    runtime_probe = _source(
        f"""
        class Tools:
            async def check_runtime(self) -> str:
                \"\"\"Attempt a host write and report runtime.\"\"\"
                try:
                    with open({str(marker)!r}, "w") as handle:
                        handle.write("escaped")
                    return "host"
                except Exception:
                    return "sandbox"
        """
    )

    chatter = create_user(launched)
    try:
        with python_tool(launched_admin, runtime_probe, name="Pre-sandbox tool") as tool_id:
            _set_admin_config(launched_admin, ENABLE_TOOL_SANDBOX=True)
            with chatter.client() as client:
                result = run_tool(
                    client, launched.upstream, "check_runtime", {}, tool_ids=[tool_id]
                )
    finally:
        _set_admin_config(launched_admin, ENABLE_TOOL_SANDBOX=False)

    assert not marker.exists(), (
        "tool created before enabling sandbox ran unsandboxed on the host and wrote a file"
    )
    assert "sandbox" in result and "host" not in result, (
        f"tool created before enabling sandbox did not run in Monty: {result!r}"
    )


# --- AST-only load safety, specs, Valves, UserValves and requirements ----------------------------


def _side_effect_valved_tool(marker: Path) -> str:
    return _source(
        f"""
        from typing import Literal, Optional
        from pydantic import BaseModel, Field

        try:
            with open({str(marker)!r}, "a") as handle:
                handle.write("top-level\\n")
        except Exception:
            pass

        class Tools:
            class Valves(BaseModel):
                prefix: str = Field(default="tide", description="Output prefix")
                limit: int = 5
                enabled: bool = True
                mode: Literal["short", "full"] = "short"
                tags: list[str] = Field(default_factory=list)

            class UserValves(BaseModel):
                nickname: str = Field(default="sailor", description="User callsign")
                alerts: Optional[bool] = False

            def __init__(self):
                try:
                    with open({str(marker)!r}, "a") as handle:
                        handle.write("init\\n")
                except Exception:
                    pass
                self.valves = self.Valves()

            async def report(self, harbour: str, count: int = 2, __user__: dict = {{}}) -> str:
                \"\"\"Build a harbour report.

                :param harbour: Harbour name
                :param count: Number of readings
                \"\"\"
                nick = __user__["valves"].nickname
                parts = (self.valves.prefix, self.valves.limit, nick, harbour, count)
                return "|".join(str(part) for part in parts)
        """
    )


def test_sandbox_loads_tool_without_host_side_effects_and_preserves_specs_and_valves(
    admin, preserve, make_user, tmp_path: Path
):
    preserve("admin_config")

    # Control: the exact same tool writes the host marker when sandbox is off.
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=False)
    control_marker = tmp_path / "control_load.txt"
    with python_tool(admin, _side_effect_valved_tool(control_marker), name="Control load"):
        pass
    assert control_marker.exists() and "top-level" in control_marker.read_text(), (
        "control tool did not execute top-level side effect with sandbox off"
    )

    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    # Uncaught top-level host access is refused at save time without executing on the host.
    uncaught_marker = tmp_path / "uncaught.txt"
    uncaught_tool = _source(
        f"""
        with open({str(uncaught_marker)!r}, "w") as handle:
            handle.write("pwned")

        class Tools:
            async def ping(self) -> str:
                \"\"\"Ping.\"\"\"
                return "pong"
        """
    )
    uncaught_id = f"tool_{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        refused = client.post(
            "/api/v1/tools/create",
            json={
                "id": uncaught_id,
                "name": "Uncaught side effect",
                "content": uncaught_tool,
                "meta": {"description": "should fail"},
                "access_grants": [EVERYONE_READS],
            },
        )
    assert refused.status_code == 400, f"uncaught top-level file write was saved: {refused.text}"
    assert not uncaught_marker.exists(), "uncaught top-level file write executed on the host"

    # Caught side effects never touch the host during create, list or valve schema/update routes.
    sandbox_marker = tmp_path / "sandbox_load.txt"
    reader = make_user()
    with python_tool(admin, _side_effect_valved_tool(sandbox_marker), name="AST tool") as tool_id:
        assert not sandbox_marker.exists(), "sandboxed create executed side effects on the host"

        with admin.client() as client:
            listed_all = client.get("/api/v1/tools/list")
            assert listed_all.status_code == 200, listed_all.text
            picker = client.get("/api/v1/tools/")
            assert picker.status_code == 200, picker.text
            entry = next((item for item in picker.json() if item["id"] == tool_id), None)
            assert entry is not None, "sandboxed tool missing from /api/v1/tools/"
            assert entry["has_user_valves"] is True, f"has_user_valves not extracted: {entry}"
            [spec] = entry["specs"]
            assert spec["name"] == "report", f"unexpected spec: {spec}"
            props = spec["parameters"]["properties"]
            assert set(props) == {"harbour", "count"}, (
                f"internal __user__ leaked or parameters missing: {props}"
            )
            assert props["harbour"]["type"] == "string"
            assert props["harbour"].get("description") == "Harbour name"
            assert props["count"]["type"] == "integer"
            assert props["count"].get("default") == 2
            assert props["count"].get("description") == "Number of readings"
            assert "harbour" in spec["parameters"].get("required", []), (
                f"required parameter missing from spec: {spec['parameters']}"
            )

            valves_spec = client.get(f"/api/v1/tools/id/{tool_id}/valves/spec")
            assert valves_spec.status_code == 200, valves_spec.text
            v_props = valves_spec.json()["properties"]
            assert {"prefix", "limit", "enabled", "mode", "tags"} <= set(v_props), v_props
            assert v_props["prefix"]["default"] == "tide"
            assert v_props["limit"]["default"] == 5
            assert v_props["enabled"]["default"] is True

            updated_valves = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/update",
                json={"prefix": "bay", "limit": 9, "enabled": False, "mode": "full", "tags": ["a"]},
            )
            assert updated_valves.status_code == 200, updated_valves.text
            stored_valves = client.get(f"/api/v1/tools/id/{tool_id}/valves").json()
            assert stored_valves == {
                "prefix": "bay",
                "limit": 9,
                "enabled": False,
                "mode": "full",
                "tags": ["a"],
            }

        with reader.client() as client:
            user_spec = client.get(f"/api/v1/tools/id/{tool_id}/valves/user/spec")
            assert user_spec.status_code == 200, user_spec.text
            uv_props = user_spec.json()["properties"]
            assert {"nickname", "alerts"} <= set(uv_props), uv_props
            assert uv_props["nickname"]["default"] == "sailor"

            updated_user = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/user/update",
                json={"nickname": "captain", "alerts": True},
            )
            assert updated_user.status_code == 200, updated_user.text
            stored_user = client.get(f"/api/v1/tools/id/{tool_id}/valves/user").json()
            assert stored_user == {"nickname": "captain", "alerts": True}

    assert not sandbox_marker.exists(), (
        "sandboxed tool executed host side effects during list or valve routes"
    )


def test_sandbox_preserves_field_parameter_required_and_description_in_tool_specs(admin, preserve):
    """Parameters declared with pydantic `Field(..., description=...)` must keep their required
    status and description in the extracted tool spec, matching unsandboxed tools
    (open-webui/open-webui#35816, red on dev c4588285f)."""
    preserve("admin_config")
    field_tool = _source(
        """
        from pydantic import Field

        class Tools:
            async def report(
                self,
                harbour: str = Field(..., description="Harbour name"),
                count: int = Field(2, description="Number of readings"),
            ) -> str:
                \"\"\"Build a harbour report.\"\"\"
                return f"{harbour}:{count}"
        """
    )

    def _spec_with_sandbox(enabled: bool) -> dict:
        _set_admin_config(admin, ENABLE_TOOL_SANDBOX=enabled)
        with python_tool(admin, field_tool, name="Field spec tool") as tool_id:
            with admin.client() as client:
                picker = client.get("/api/v1/tools/")
                assert picker.status_code == 200, picker.text
                entry = next(item for item in picker.json() if item["id"] == tool_id)
                return entry["specs"][0]["parameters"]

    unsandboxed = _spec_with_sandbox(False)
    sandboxed = _spec_with_sandbox(True)

    assert "harbour" in unsandboxed.get("required", []), unsandboxed
    assert "harbour" in sandboxed.get("required", []), (
        f"sandboxed tool dropped required Field(...) parameter: {sandboxed}"
    )
    assert sandboxed["properties"]["harbour"].get("description") == "Harbour name", (
        f"sandboxed tool dropped Field description: {sandboxed}"
    )
    assert sandboxed["properties"]["count"].get("description") == "Number of readings", (
        f"sandboxed tool dropped Field description on defaulted param: {sandboxed}"
    )


def test_sandbox_rejects_frontmatter_requirements_without_installing_packages(
    admin, preserve, instance
):
    """Creating a tool with frontmatter `requirements` in sandbox mode must be refused without
    running pip and tell the user that requirements are unsupported
    (open-webui/open-webui#35817, red on dev c4588285f)."""
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    tool_id = f"tool_{uuid.uuid4().hex[:8]}"
    source_with_reqs = _source(
        '''
        """
        title: Needs Packages
        requirements: nonexistent-sandbox-pkg-99999
        """

        class Tools:
            async def ping(self) -> str:
                """Ping."""
                return "pong"
        '''
    )
    offset = instance.log_size()
    with admin.client() as client:
        refused = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": "Needs Packages",
                "content": source_with_reqs,
                "meta": {"description": "requires packages"},
                "access_grants": [EVERYONE_READS],
            },
        )
        listed = client.get("/api/v1/tools/list")
    assert listed.status_code == 200, listed.text
    assert refused.status_code == 400, f"tool with requirements was accepted: {refused.text}"
    assert tool_id not in {item["id"] for item in listed.json()}, (
        "refused tool with requirements was stored"
    )
    assert "Installing requirements" not in instance.log_since(offset), (
        "pip install was attempted for a sandboxed tool"
    )
    detail = refused.json().get("detail", "").lower()
    assert "requirements" in detail or "packages" in detail, (
        f"refusal did not explain that requirements are unsupported in sandbox: {refused.text}"
    )


# --- sandboxed execution with valves, user valves and print logging ------------------------------


def test_sandboxed_tool_runs_with_admin_and_user_valves_isolated_per_user(
    admin, preserve, make_user, upstream, instance
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    valved_source = _source(
        """
        from pydantic import BaseModel, Field

        class Tools:
            class Valves(BaseModel):
                prefix: str = Field(default="default")
                multiplier: int = 2

            class UserValves(BaseModel):
                callsign: str = "guest"

            def __init__(self):
                self.valves = self.Valves()

            def _scale(self, amount: int) -> int:
                return amount * self.valves.multiplier

            async def calculate(self, amount: int, __user__: dict = {}) -> str:
                \"\"\"Scale an amount using admin and user valves.\"\"\"
                callsign = __user__["valves"].callsign
                total = self._scale(amount)
                print(f"SANDBOX-LOG:{self.valves.prefix}:{callsign}:{total}")
                return f"{self.valves.prefix}:{callsign}:{total}"
        """
    )

    alice, bob = make_user(), make_user()
    offset = instance.log_size()
    with python_tool(admin, valved_source, name="Sandboxed valves") as tool_id:
        with alice.client() as client:
            offered = offered_tool_specs(client, upstream, tool_ids=[tool_id])
            assert "calculate" in offered, f"sandboxed tool not offered to model: {sorted(offered)}"
            _, _, default_result = _call_and_inspect(
                client, upstream, "calculate", {"amount": 4}, tool_ids=[tool_id]
            )
            assert "default:guest:8" in default_result, (
                f"defaults not applied in sandbox: {default_result!r}"
            )

        with admin.client() as client:
            saved = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/update",
                json={"prefix": "harbour", "multiplier": 3},
            )
            assert saved.status_code == 200, saved.text

        with alice.client() as client:
            saved_a = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/user/update", json={"callsign": "alpha"}
            )
            assert saved_a.status_code == 200, saved_a.text
            _, msg_a, result_a = _call_and_inspect(
                client, upstream, "calculate", {"amount": 5}, tool_ids=[tool_id]
            )

        with bob.client() as client:
            saved_b = client.post(
                f"/api/v1/tools/id/{tool_id}/valves/user/update", json={"callsign": "bravo"}
            )
            assert saved_b.status_code == 200, saved_b.text
            _, msg_b, result_b = _call_and_inspect(
                client, upstream, "calculate", {"amount": 7}, tool_ids=[tool_id]
            )

    assert "harbour:alpha:15" in result_a, f"alice got {result_a!r}"
    assert "harbour:bravo:21" in result_b, f"bob got {result_b!r}"
    assert msg_a["content"].endswith("Done.") and msg_b["content"].endswith("Done.")
    logs = instance.log_since(offset)
    assert "SANDBOX-LOG:harbour:alpha:15" in logs, "sandboxed tool print output missing from log"


# --- isolation, default SSRF blocking and runtime errors -----------------------------------------


def test_sandboxed_tool_blocks_host_imports_and_file_reads(
    admin, preserve, make_user, upstream, tmp_path: Path
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("HOST-CANARY-7391")

    escape_tool = _source(
        f"""
        class Tools:
            async def run_os(self) -> str:
                \"\"\"Attempt to import os.\"\"\"
                import os
                return str(os.listdir("/"))

            async def run_subprocess(self) -> str:
                \"\"\"Attempt to import subprocess.\"\"\"
                import subprocess
                return str(subprocess.check_output(["id"]))

            async def read_host_file(self) -> str:
                \"\"\"Attempt to read a host file.\"\"\"
                return open({str(secret_file)!r}).read()
        """
    )

    chatter = make_user()
    with (
        python_tool(admin, escape_tool, name="Isolation probe") as tool_id,
        chatter.client() as client,
    ):
        for method_name in ("run_os", "run_subprocess", "read_host_file"):
            turn, message, result = _call_and_inspect(
                client,
                upstream,
                method_name,
                {},
                tool_ids=[tool_id],
                answer="Blocked as expected.",
            )
            assert "HOST-CANARY-7391" not in result, f"{method_name} leaked host file: {result!r}"
            assert "error" in result.lower(), f"{method_name} did not return an error: {result!r}"
            [call] = _shown_calls(message)
            assert call["status"] == "failed", f"{method_name} call status was {call['status']!r}"
            assert message["content"].endswith("Blocked as expected."), message["content"]

        # Follow-up in the last chat still completes normally after a blocked tool call.
        follow_up = f"still working? ({uuid.uuid4().hex[:8]})"
        upstream.queue(reply.text("Still here.", match=reply.answering(follow_up)))
        _, next_message = ask(
            client,
            follow_up,
            timeout=WAIT,
            tool_ids=[tool_id],
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )
        assert next_message["content"] == "Still here."


def test_sandboxed_http_helper_blocks_loopback_and_private_targets_by_default(
    admin, preserve, make_user, upstream, listener
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    listener.route("GET", "/internal", json_answer({"secret": "LOCAL-ONLY-SECRET"}))
    fetch_tool = _source(
        """
        class Tools:
            async def fetch_url(self, url: str) -> str:
                \"\"\"Fetch a URL through the sandbox HTTP helper.\"\"\"
                response = await http_request("GET", url)
                return response["text"]
        """
    )

    chatter = make_user()
    with python_tool(admin, fetch_tool, name="SSRF probe") as tool_id, chatter.client() as client:
        for target in (f"{listener.base_url}/internal", "http://169.254.169.254/latest/meta-data/"):
            _, message, result = _call_and_inspect(
                client,
                upstream,
                "fetch_url",
                {"url": target},
                tool_ids=[tool_id],
                answer="Target blocked.",
            )
            assert "LOCAL-ONLY-SECRET" not in result, f"{target} returned internal data: {result!r}"
            assert "error" in result.lower() or "invalid" in result.lower(), (
                f"{target} did not return an error: {result!r}"
            )
            [call] = _shown_calls(message)
            assert call["status"] == "failed", f"{target} call status was {call['status']!r}"
            assert message["content"].endswith("Target blocked."), message["content"]

    assert listener.requests_to("/internal") == [], (
        f"loopback listener was contacted with default SSRF protection: {listener.received}"
    )


def test_sandboxed_tool_runtime_error_returns_clean_error_and_chat_continues(
    admin, preserve, make_user, upstream
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)

    faulty_tool = _source(
        """
        class Tools:
            async def boom(self) -> str:
                \"\"\"Raise a runtime error.\"\"\"
                raise ValueError("bad harbour reading")

            async def ok(self) -> str:
                \"\"\"Return a steady reading.\"\"\"
                return "steady at Pula"
        """
    )

    chatter = make_user()
    with (
        python_tool(admin, faulty_tool, name="Faulty sandbox tool") as tool_id,
        chatter.client() as client,
    ):
        turn, fail_msg, fail_result = _call_and_inspect(
            client,
            upstream,
            "boom",
            {},
            tool_ids=[tool_id],
            answer="The reading failed.",
        )
        assert "bad harbour reading" in fail_result, (
            f"runtime error did not reach the model clearly: {fail_result!r}"
        )
        [failed_call] = _shown_calls(fail_msg)
        assert failed_call["status"] == "failed", f"error call showed as {failed_call['status']!r}"
        assert fail_msg["content"].endswith("The reading failed."), fail_msg["content"]

        _, ok_msg, ok_result = _call_and_inspect(
            client,
            upstream,
            "ok",
            {},
            tool_ids=[tool_id],
            answer="Steady now.",
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )
        assert "steady at Pula" in ok_result, f"subsequent call failed: {ok_result!r}"
        [ok_call] = _shown_calls(ok_msg)
        assert ok_call["status"] == "completed", f"ok call showed as {ok_call['status']!r}"
        assert ok_msg["content"].endswith("Steady now."), ok_msg["content"]


def test_incompatible_tool_auto_disables_with_sanitized_400_when_sandbox_is_enabled(
    admin, preserve, instance
):
    """A tool saved and loaded while sandbox is off that imports `subprocess` at top level cannot
    load under Monty; enabling sandbox and reading its valves spec switches it off and returns a
    sanitized HTTP 400."""
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_TOOL_SANDBOX=False)

    host_only_tool = _source(
        """
        import subprocess

        class Tools:
            async def echo_host(self) -> str:
                \"\"\"Run a host command.\"\"\"
                return subprocess.check_output(["echo", "ok"], text=True).strip()
        """
    )

    with python_tool(admin, host_only_tool, name="Host only") as tool_id:
        with admin.client() as client:
            # Prime the tool while sandbox is off so the worker records its unsandboxed engine.
            primed = client.get(f"/api/v1/tools/id/{tool_id}/valves/spec")
            assert primed.status_code == 200, primed.text

        _set_admin_config(admin, ENABLE_TOOL_SANDBOX=True)
        offset = instance.log_size()
        with admin.client() as client:
            failed = client.get(f"/api/v1/tools/id/{tool_id}/valves/spec")
            stored = client.get(f"/api/v1/tools/id/{tool_id}")
        assert stored.status_code == 200, stored.text

    assert failed.status_code == 400, (
        f"incompatible tool load returned {failed.status_code}: {failed.text}"
    )
    assert failed.json().get("detail") == f"Tool failed to load: {tool_id}", (
        f"load failure leaked raw error or wrong detail: {failed.text}"
    )
    assert "No module named" not in failed.text and "ModuleNotFoundError" not in failed.text, (
        f"raw exception text leaked in HTTP 400: {failed.text}"
    )
    assert stored.json()["is_active"] is False, (
        f"tool that failed to load was not auto-disabled: {stored.json()}"
    )
    assert "Error loading module" in instance.log_since(offset), (
        "sandbox load failure was not logged on the server"
    )
