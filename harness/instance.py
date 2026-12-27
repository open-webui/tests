"""Boot a scratch Open WebUI from the checkout and tear it down again.

The instance runs in its own process on a free port against a scratch data directory, with the
mock upstream as its only model provider, so a test can read its log, measure its process and
script every model reply; on Linux the process is forked from a server that has the heavy
libraries imported already (`harness.preload`). When the checkout has a built frontend it is
served too, which is what the browser suite drives. `restart()` stops the server and starts it
again on the same address, data and settings, as a redeploy does under a page that stays open.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlsplit

import httpx
import pytest

from harness import backends, preload
from harness.upstream import MockUpstream

ADMIN_EMAIL = "admin@example.com"
ADMIN_PASSWORD = "adminpassword123"
WEBUI_SECRET_KEY = "integration-secret-key"  # also the key OAuth client info is encrypted with
# a token this close to its end is signed in afresh before it goes out
RENEW_BEFORE_S = 120

BOOT_IMPORT = """
import os, sys
if os.environ.get("COVERAGE_PROCESS_START"):
    import coverage
    coverage.process_startup()
sys.path.insert(0, sys.argv[1])
os.chdir(sys.argv[1])
import uvicorn
import open_webui.main  # noqa: F401
"""
# `loop="none"` as `open-webui serve` does: uvicorn's default loop leaves Windows sockets unwired
BOOT_SERVE = """uvicorn.run(
    "open_webui.main:app",
    host="127.0.0.1",
    port=int(sys.argv[2]),
    workers=1,
    loop="none" if sys.platform == "win32" else "auto",
    log_level="warning",
)
"""
LAUNCHER = BOOT_IMPORT + BOOT_SERVE
# each attempt is a whole boot; a port taken on every one is held on purpose
PORT_ATTEMPTS = 3


# set, not just unset: open_webui.env fills unset names from the checkout's .env
SHAREABLE_KINDS = (
    "WORKSPACE_MODELS",
    "WORKSPACE_KNOWLEDGE",
    "WORKSPACE_PROMPTS",
    "WORKSPACE_TOOLS",
    "WORKSPACE_SKILLS",
    "NOTES",
    "CANVAS",
    "FOLDERS",
)

ISOLATED_ENV = {
    "DATABASE_TYPE": "",
    "OPENAI_API_BASE_URLS": "",
    "OPENAI_API_KEYS": "",
    "OPENAI_API_CONFIGS": "",
    "ENABLE_LOGIN_FORM": "true",
    "GLOBAL_LOG_LEVEL": "",
    "STORAGE_PROVIDER": "local",
    "VECTOR_DB": "chroma",
    "CHROMA_HTTP_HOST": "",
    "REDIS_URL": "",
    "REDIS_SENTINEL_HOSTS": "",
    "WEBSOCKET_MANAGER": "",
    "WEBUI_ADMIN_EMAIL": "",
    "WEBUI_ADMIN_PASSWORD": "",
    # libc asks again for a lost DNS reply only after 5s, longer than a refusal test allows
    "RES_OPTIONS": "timeout:1 attempts:5",
}


def isolated_env(settings: dict[str, str]) -> dict[str, str]:
    """The caller's environment with `settings` and nothing that reaches the caller's services."""
    env = {**os.environ, **ISOLATED_ENV, **settings}
    derived = {
        "DATABASE_URL": f"sqlite:///{env['DATA_DIR']}/webui.db",
        "WEBSOCKET_REDIS_URL": env["REDIS_URL"],
    }
    env.update({name: value for name, value in derived.items() if name not in settings})
    return env


def without_colour(log: str) -> str:
    """The log as plain text: loguru colours it when it sees a CI provider's environment."""
    return re.sub(r"\x1b\[[0-9;]*m", "", log)


def resolve_backend() -> Path | None:
    env = os.getenv("OPEN_WEBUI_SOURCE_DIR")
    if env:
        candidate = Path(env).expanduser()
        return candidate if candidate.is_dir() else None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "open-webui" / "backend"
        if (candidate / "open_webui" / "retrieval" / "web" / "utils.py").is_file():
            return candidate
    return None


def resolve_frontend_build(backend: Path) -> Path | None:
    """The built frontend: `OPEN_WEBUI_BUILD_DIR`, else `build/` next to the backend."""
    env = os.getenv("OPEN_WEBUI_BUILD_DIR")
    candidate = Path(env).expanduser() if env else backend.parent / "build"
    return candidate if (candidate / "index.html").is_file() else None


def free_port(host: str = "127.0.0.1") -> int:
    # a port free on loopback can still be taken on the address the server binds
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


class PortTaken(Exception):
    """The backend exited because another process bound its port after `free_port()` found it."""


class RenewedToken:
    """A sign-in token that is signed in afresh shortly before it ends, as a script does.

    Open WebUI ends the token of a password sign-in after 15 minutes (since dev 32476a1ca2), so an
    account that lives for a whole run would be refused halfway through it. Its holder's
    `sign_in_again()` returns a new token, or None when the sign-in asks for more (a second step),
    which keeps the old one. A release's token lasts weeks and an API key has no end, so neither
    is renewed.
    """

    def __set_name__(self, holder_class: type, name: str) -> None:
        self.slot = f"_{name}"

    def __get__(self, holder, holder_class: type | None = None) -> str:
        if holder is None:
            raise AttributeError(self.slot)  # a dataclass field with no default
        token = getattr(holder, self.slot)
        if _ends_within(token, RENEW_BEFORE_S):
            token = holder.sign_in_again() or token
            setattr(holder, self.slot, token)
        return token

    def __set__(self, holder, token: str) -> None:
        setattr(holder, self.slot, token)


def _ends_within(token: str, seconds: float) -> bool:
    parts = token.split(".")
    if len(parts) != 3:
        return False
    try:
        claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    except ValueError:
        return False
    end = claims.get("exp") if isinstance(claims, dict) else None
    return isinstance(end, (int, float)) and end - time.time() < seconds


def password_sign_in(base_url: str, email: str, password: str) -> str | None:
    """The token a script's password sign-in gets, or None when it gets none."""
    answer = httpx.post(
        f"{base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )
    return answer.json().get("token") if answer.status_code == 200 else None


@dataclass
class LaunchedInstance:
    base_url: str
    pid: int
    log_path: Path
    data_dir: Path
    admin_token: str = RenewedToken()
    upstream: MockUpstream
    serves_frontend: bool
    database_url: str = ""
    redis_url: str = ""
    stop_server: Callable[[], None] | None = field(default=None, repr=False)
    start_server: Callable[[], int] | None = field(default=None, repr=False)
    # a no-auth instance signs its first visitor in as the admin with empty ones
    admin_sign_in: tuple[str, str] = (ADMIN_EMAIL, ADMIN_PASSWORD)
    admin_created_second: int | None = None

    def sign_in_again(self) -> str | None:
        return password_sign_in(self.base_url, *self.admin_sign_in)

    def client(self, token: str | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {token or self.admin_token}"},
            timeout=120.0,
        )

    def restart(self) -> None:
        """Stop the server (SIGTERM, as a redeploy does) and start it again, healthy."""
        self.stop()
        self.start()

    def stop(self) -> None:
        self.stop_server()

    def start(self) -> None:
        """Start the stopped server again on the same port, data and settings."""
        self.pid = self.start_server()

    def log_size(self) -> int:
        return self.log_path.stat().st_size

    def log_since(self, offset: int) -> str:
        with open(self.log_path, "rb") as handle:
            handle.seek(offset)
            return without_colour(handle.read().decode("utf-8", errors="replace"))

    def rss_bytes(self) -> int:
        """Resident set size of the server, without a third-party dependency.

        On Windows a venv's python.exe is a launcher whose child is the interpreter, so the
        working sets of the pid and its children are summed.
        """
        if sys.platform == "win32":
            query = (
                f"Get-CimInstance Win32_Process | Where-Object {{ $_.ProcessId -eq {self.pid} "
                f"-or $_.ParentProcessId -eq {self.pid} }} "
                "| Measure-Object WorkingSetSize -Sum | Select-Object -ExpandProperty Sum"
            )
            command = ["powershell", "-NoProfile", "-Command", query]
            return int(subprocess.check_output(command, text=True).strip())
        status = Path(f"/proc/{self.pid}/status").read_text().splitlines()
        rss_line = next(line for line in status if line.startswith("VmRSS:"))
        return int(rss_line.split()[1]) * 1024

    def cpu_seconds(self) -> float:
        """User plus system time the server has burned, read the same way as `rss_bytes`."""
        if sys.platform == "win32":
            query = (
                f"Get-CimInstance Win32_Process | Where-Object {{ $_.ProcessId -eq {self.pid} "
                f"-or $_.ParentProcessId -eq {self.pid} }} "
                "| Measure-Object -Property UserModeTime, KernelModeTime -Sum "
                "| Measure-Object -Property Sum -Sum | Select-Object -ExpandProperty Sum"
            )
            command = ["powershell", "-NoProfile", "-Command", query]
            return int(subprocess.check_output(command, text=True).strip()) / 1e7
        fields = Path(f"/proc/{self.pid}/stat").read_text().rsplit(") ", 1)[1].split()
        utime, stime = int(fields[11]), int(fields[12])
        return (utime + stime) / os.sysconf("SC_CLK_TCK")


def launch(upstream: MockUpstream, extra_env: dict[str, str]) -> Iterator[LaunchedInstance]:
    """Boot, seed the admin, yield, tear down. Use it as the body of a generator fixture.

    A first boot whose port another process took starts over on a new port with fresh data and
    services, unless the caller brought the data, which that boot has already written to.
    """
    brings_data = "DATA_DIR" in extra_env or "DATABASE_URL" in extra_env
    for attempt in range(1, PORT_ATTEMPTS + 1):
        booting = _launch_once(upstream, extra_env)
        try:
            launched = next(booting)
        except PortTaken as taken:
            if brings_data or attempt == PORT_ATTEMPTS:
                pytest.fail(str(taken))
            warnings.warn(f"booting again on a new port: {str(taken).splitlines()[0]}")
            continue
        with contextlib.closing(booting):
            yield launched
        return


def _launch_once(upstream: MockUpstream, extra_env: dict[str, str]) -> Iterator[LaunchedInstance]:
    backend = resolve_backend()
    if backend is None:
        pytest.skip("open-webui backend source not found (set OPEN_WEBUI_SOURCE_DIR)")
    build = resolve_frontend_build(backend)
    services = contextlib.ExitStack()
    service_env = services.enter_context(backends.services_for(extra_env, backend=backend))

    scratch = Path(tempfile.mkdtemp(prefix="owui-integration-"))
    for name in ("data", "static"):
        (scratch / name).mkdir()
    if "DATABASE_URL" not in service_env and not any(
        name in extra_env for name in backends.SKIP_SQLITE_TEMPLATE_KEYS
    ):
        shutil.copyfile(backends.sqlite_template(backend), scratch / "data" / "webui.db")
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    # a setting can name the instance's own address, which is only known here
    extra_env = {name: value.replace("{base_url}", base_url) for name, value in extra_env.items()}
    env = isolated_env(
        {
            "PYTHONUNBUFFERED": "1",
            "WEBUI_SECRET_KEY": WEBUI_SECRET_KEY,
            "WEBUI_AUTH": "true",
            "WEBUI_URL": base_url,
            # socket.io derives its allowed origins from this; a mismatch is a 403 on the handshake
            "CORS_ALLOW_ORIGIN": "*",
            "DATA_DIR": str(scratch / "data"),
            "STATIC_DIR": str(scratch / "static"),
            "FRONTEND_BUILD_DIR": str(build or scratch / "build"),
            "OFFLINE_MODE": "true",
            # release builds check update.openwebui.com on admin load when OFFLINE_MODE is off
            "ENABLE_VERSION_UPDATE_CHECK": "false",
            # argon2 is faster than bcrypt cost 12 at sign-up and sign-in; bcrypt tests override it
            "PASSWORD_HASH_ALGORITHM": "argon2",
            # ephemeral scratch database; durability across power loss is not needed
            "DATABASE_SQLITE_PRAGMA_SYNCHRONOUS": "OFF",
            # the stand-in video provider finishes a job in one poll; 5s between polls only waits
            "VIDEO_GENERATION_POLL_INTERVAL": "0.2",
            "RAG_EMBEDDING_ENGINE": "openai",  # served by the mock, so nothing is downloaded
            # its default is the hardcoded api.openai.com, not OPENAI_API_BASE_URL
            "RAG_OPENAI_API_BASE_URL": upstream.base_url,
            "RAG_OPENAI_API_KEY": "sk-mock",
            "ENABLE_OLLAMA_API": "false",
            "ENABLE_OPENAI_API": "true",
            "OPENAI_API_BASE_URL": upstream.base_url,
            "OPENAI_API_KEY": "sk-mock",
            "OPENAI_API_BASE_URLS": upstream.base_url,
            "OPENAI_API_KEYS": "sk-mock",
            # tests share items as regular owners, which takes each kind's sharing switch
            **{f"USER_PERMISSIONS_{kind}_ALLOW_SHARING": "true" for kind in SHAREABLE_KINDS},
            **service_env,
            **extra_env,
        }
    )
    log_path = scratch / "server.log"
    log_path.touch()
    processes: list[subprocess.Popen | preload.ForkedProcess] = []

    def start() -> int:
        process = preload.fork(
            backend, port, env, log_path, BOOT_IMPORT, BOOT_SERVE, ISOLATED_ENV
        ) or _start_plain(backend, port, env, log_path)
        processes.append(process)
        _wait_for_health(process, base_url, log_path)
        return process.pid

    # an admin from WEBUI_ADMIN_EMAIL exists from boot and has closed sign-up
    env_admin = (env["WEBUI_ADMIN_EMAIL"], env["WEBUI_ADMIN_PASSWORD"])
    admin_sign_in = (ADMIN_EMAIL, ADMIN_PASSWORD)
    if env["WEBUI_AUTH"].lower() == "false":
        admin_sign_in = ("", "")
    elif all(env_admin):
        admin_sign_in = env_admin
    try:
        start()
        joined_existing = False
        if env["WEBUI_AUTH"].lower() == "false":
            # the web client's empty sign-in, which makes the first visitor the admin
            signup = httpx.post(
                f"{base_url}/api/v1/auths/signin",
                json={"email": "", "password": ""},
                timeout=60.0,
            )
        elif all(env_admin):
            signup = httpx.post(
                f"{base_url}/api/v1/auths/signin",
                json={"email": env_admin[0], "password": env_admin[1]},
                timeout=60.0,
            )
        else:
            signup = httpx.post(
                f"{base_url}/api/v1/auths/signup",
                json={"name": "Admin", "email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
                timeout=60.0,
            )
            if signup.status_code != 200 and "DATABASE_URL" in extra_env:
                # an instance joining a database another instance seeded
                joined_existing = True
                signup = httpx.post(
                    f"{base_url}/api/v1/auths/signin",
                    json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
                    timeout=60.0,
                )
        if signup.status_code != 200:
            pytest.fail(f"admin signup failed: HTTP {signup.status_code} {signup.text}")
        admin_created_second = None if joined_existing else int(time.time())
        yield LaunchedInstance(
            base_url=base_url,
            pid=processes[-1].pid,
            log_path=log_path,
            data_dir=scratch / "data",
            admin_token=signup.json()["token"],
            upstream=upstream,
            serves_frontend=build is not None,
            database_url=env["DATABASE_URL"],
            redis_url=env["REDIS_URL"],
            stop_server=lambda: _stop_process(processes[-1]),
            start_server=start,
            admin_sign_in=admin_sign_in,
            admin_created_second=admin_created_second,
        )
    finally:
        for process in processes:
            _stop_process(process)
        keep_logs_in = os.getenv("OPEN_WEBUI_LOG_DIR")
        if keep_logs_in:
            Path(keep_logs_in).mkdir(parents=True, exist_ok=True)
            shutil.copy(log_path, Path(keep_logs_in) / f"server-{port}.log")
        shutil.rmtree(scratch, ignore_errors=True)
        services.close()


def _start_plain(backend: Path, port: int, env: dict[str, str], log_path: Path) -> subprocess.Popen:
    # an undrained pipe wedges the child once startup output fills it
    with open(log_path, "a", encoding="utf-8") as log_file:
        return subprocess.Popen(
            [sys.executable, "-c", LAUNCHER, str(backend), str(port)],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )


def _stop_process(process: subprocess.Popen | preload.ForkedProcess) -> None:
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()


def _wait_past_second(second: int) -> None:
    # user.created_at uses whole seconds, so a later admin in the same second can win the id tie
    deadline = time.monotonic() + 2.0
    while int(time.time()) <= second and time.monotonic() < deadline:
        time.sleep(min(1.0, max(0.01, second + 1 - time.time())))


def _wait_for_health(
    proc: subprocess.Popen | preload.ForkedProcess, base_url: str, log_path: Path
) -> None:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log = log_path.read_text(encoding="utf-8", errors="replace")
            failure = f"backend exited during boot (code {proc.returncode}):\n{log[-4000:]}"
            port = urlsplit(base_url).port
            # a forked instance logs its shutdown traceback after the bind error
            if f"error while attempting to bind on address ('127.0.0.1', {port})" in log:
                raise PortTaken(f"port {port} was taken before the backend bound it; {failure}")
            pytest.fail(failure)
        try:
            if httpx.get(f"{base_url}/health", timeout=3.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.025)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    pytest.fail(f"backend did not become healthy within 300s:\n{tail}")
