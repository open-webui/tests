"""Put the scratch instances on a real Postgres and Redis when a run asks for it.

`OWUI_TEST_DATABASE=postgres` gives every instance `launch` boots a database of its own on one
embedded Postgres (`pgserver`) per session, dropped when the instance stops. `OWUI_TEST_REDIS=1`
gives every instance a `redis-server` of its own on a free port, and sets what Open WebUI needs
to keep its sockets, config sync and task tracking there. Without them every instance stays on
SQLite and in-process state, as before.

An instance that brings its own database or Redis keeps it: a `DATABASE_URL`, a `DATA_DIR`
holding a `webui.db` a test prepared, or any Redis setting (the stand-ins under `integration/`).
`write_rows` and `read_rows` run one statement on an instance's own database, whichever it is.
`RedisProcess` is a `redis-server` a test can stop, start and restart with its data kept.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Iterator

import pytest

DATABASE = os.getenv("OWUI_TEST_DATABASE", "sqlite").strip().lower() or "sqlite"
REDIS = os.getenv("OWUI_TEST_REDIS", "").strip().lower() in ("1", "true", "yes")

if DATABASE not in ("sqlite", "postgres"):
    raise RuntimeError(f"OWUI_TEST_DATABASE must be sqlite or postgres, not {DATABASE!r}")

REDIS_SETTINGS = ("REDIS_URL", "WEBSOCKET_REDIS_URL", "WEBSOCKET_MANAGER", "REDIS_SENTINEL_HOSTS")

SKIP_PG_TEMPLATE_KEYS = (
    "DATABASE_TYPE",
    "DATABASE_SCHEMA",
    "DATABASE_URL",
    "DATABASE_MIGRATION_URL",
    "DATA_DIR",
    "ENABLE_DB_MIGRATIONS",
)
SKIP_SQLITE_TEMPLATE_KEYS = (
    "DATABASE_TYPE",
    "DATA_DIR",
    "DATABASE_URL",
    "DATABASE_MIGRATION_URL",
    "DATABASE_SCHEMA",
    "DATABASE_ENABLE_SQLITE_WAL",
    "ENABLE_DB_MIGRATIONS",
)

_postgres = None
_pg_admin_conn = None
_pg_templates: dict[Path, str] = {}
_sqlite_templates: dict[Path, Path] = {}
_template_lock = threading.Lock()


def on_postgres(instance) -> bool:
    """Whether a launched instance keeps its data in Postgres."""
    return instance.database_url.startswith("postgres")


def _brings_own_database(extra_env: dict[str, str]) -> bool:
    data_dir = extra_env.get("DATA_DIR")
    return "DATABASE_URL" in extra_env or bool(data_dir and (Path(data_dir) / "webui.db").exists())


def _close_pg_admin_conn() -> None:
    global _pg_admin_conn
    conn, _pg_admin_conn = _pg_admin_conn, None
    if conn is not None:
        with contextlib.suppress(Exception):
            conn.close()


def _pg_admin_exec(server, *statements: str) -> None:
    """Run autocommit DDL statements against the maintenance `postgres` database."""
    global _pg_admin_conn
    try:
        import psycopg
    except ImportError:
        for statement in statements:
            server.psql(statement)
        return
    uri = server.get_uri("postgres")
    for attempt in range(2):
        try:
            if _pg_admin_conn is None or _pg_admin_conn.closed:
                _pg_admin_conn = psycopg.connect(uri, autocommit=True)
            for statement in statements:
                _pg_admin_conn.execute(statement)
            return
        except psycopg.OperationalError:
            _close_pg_admin_conn()
            if attempt == 1:
                raise


def _run_alembic_upgrade(backend: Path, database_url: str) -> None:
    """Run `alembic upgrade head` in a subprocess so `open_webui` is never imported here."""
    scratch = Path(tempfile.mkdtemp(prefix="owui-migrate-"))
    (scratch / "data").mkdir()
    (scratch / "static").mkdir()
    env = {
        **os.environ,
        "DATABASE_TYPE": "",
        "DATABASE_SCHEMA": "",
        "REDIS_URL": "",
        "REDIS_SENTINEL_HOSTS": "",
        "WEBSOCKET_MANAGER": "",
        "WEBSOCKET_REDIS_URL": "",
        "OFFLINE_MODE": "true",
        "WEBUI_SECRET_KEY": "integration-secret-key",
        "DATA_DIR": str(scratch / "data"),
        "STATIC_DIR": str(scratch / "static"),
        "DATABASE_URL": database_url,
        "PYTHONPATH": str(backend),
    }
    env.pop("DATABASE_MIGRATION_URL", None)
    env.pop("COVERAGE_PROCESS_START", None)
    try:
        ran = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=backend / "open_webui",
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if ran.returncode != 0:
            raise RuntimeError(
                f"alembic upgrade head failed ({ran.returncode}):\n{ran.stderr[-3000:]}"
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _postgres_server():
    global _postgres
    if _postgres is None:
        pgserver = pytest.importorskip("pgserver", reason="needs pgserver (the postgres extra)")
        pgdata = tempfile.mkdtemp(prefix="owui-pg-")
        _postgres = pgserver.get_server(pgdata, cleanup_mode="stop")
        _pg_admin_exec(
            _postgres,
            "ALTER SYSTEM SET fsync = off;",
            "ALTER SYSTEM SET full_page_writes = off;",
            "ALTER SYSTEM SET synchronous_commit = off;",
            "ALTER SYSTEM SET autovacuum = off;",
            "ALTER SYSTEM SET checkpoint_timeout = '1h';",
            "ALTER SYSTEM SET max_wal_size = '4GB';",
            "SELECT pg_reload_conf();",
        )
        atexit.register(shutil.rmtree, pgdata, ignore_errors=True)
        atexit.register(_postgres.cleanup)
        # LIFO: close our admin connection before stopping Postgres
        atexit.register(_close_pg_admin_conn)
    return _postgres


def _postgres_template(server, backend: Path) -> str:
    """A pre-migrated empty database on `server`, created once per checkout."""
    key = backend.resolve()
    with _template_lock:
        if key not in _pg_templates:
            suffix = f"_{len(_pg_templates)}" if _pg_templates else ""
            template_name = f"owui_migrated_template{suffix}"
            _pg_admin_exec(server, f"CREATE DATABASE {template_name};")
            try:
                _run_alembic_upgrade(backend, server.get_uri(template_name))
            except Exception:
                _pg_admin_exec(server, f"DROP DATABASE IF EXISTS {template_name} WITH (FORCE);")
                raise
            _pg_templates[key] = template_name
        return _pg_templates[key]


def sqlite_template(backend: Path) -> Path:
    """A pre-migrated empty SQLite database in WAL mode, created once per checkout."""
    key = backend.resolve()
    with _template_lock:
        if key not in _sqlite_templates:
            template_dir = Path(tempfile.mkdtemp(prefix="owui-sqlite-template-"))
            atexit.register(shutil.rmtree, template_dir, ignore_errors=True)
            template_db = template_dir / "template.db"
            _run_alembic_upgrade(backend, f"sqlite:///{template_db}")
            with contextlib.closing(sqlite3.connect(template_db)) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            _sqlite_templates[key] = template_db
        return _sqlite_templates[key]


@contextlib.contextmanager
def postgres_database(template: bool = False, backend: Path | None = None) -> Iterator[str]:
    """A database of its own on the session's embedded Postgres; yields its URL."""
    server = _postgres_server()
    name = f"owui_{uuid.uuid4().hex[:12]}"
    if template and backend is not None:
        template_name = _postgres_template(server, backend)
        _pg_admin_exec(
            server,
            f"CREATE DATABASE {name} TEMPLATE {template_name} STRATEGY FILE_COPY;",
        )
    else:
        _pg_admin_exec(server, f"CREATE DATABASE {name};")
    try:
        yield server.get_uri(name)
    finally:
        _pg_admin_exec(server, f"DROP DATABASE IF EXISTS {name} WITH (FORCE);")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def redis_server() -> Iterator[str]:
    """A redis-server of its own on a free port, for as long as the block runs; yields its URL."""
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.skip("needs a redis-server binary on PATH")
    port = _free_port()
    command = [binary, "--port", str(port), "--bind", "127.0.0.1", "--save", ""]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 10
        while not _answers_ping(port):
            if process.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"redis-server did not start on port {port}")
            time.sleep(0.02)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        process.terminate()
        process.wait(timeout=10)


def _answers_ping(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1) as connection:
            connection.sendall(b"PING\r\n")
            return connection.recv(16).startswith(b"+PONG")
    except OSError:
        return False


def wait_until(condition: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.25)
    return condition()


class RedisProcess:
    """A redis-server on a fixed port that the test can stop and start again."""

    def __init__(self, *options: str):
        binary = shutil.which("redis-server")
        if binary is None:
            pytest.skip("needs a redis-server binary on PATH")
        self.workdir = Path(tempfile.mkdtemp(prefix="owui-redis-"))
        self.port = _free_port()
        self.command = [
            binary,
            "--port",
            str(self.port),
            "--bind",
            "127.0.0.1",
            "--save",
            "",
            "--dir",
            str(self.workdir),
            *options,
        ]
        self.process: subprocess.Popen | None = None
        self.url = f"redis://127.0.0.1:{self.port}/0"

    def start(self) -> None:
        self.process = subprocess.Popen(
            self.command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
        )
        if not wait_until(lambda: _answers_ping(self.port), timeout=10):
            pytest.fail(f"redis-server did not start on port {self.port}")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)

    def restart(self, outage: float = 0.0) -> None:
        """Save to disk, stop, stay down for `outage` seconds and start on the saved data."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as connection:
            connection.sendall(b"SHUTDOWN SAVE\r\n")
            connection.recv(64)
        if self.process:
            self.process.wait(timeout=10)
        time.sleep(outage)
        self.start()

    def close(self) -> None:
        self.stop()
        shutil.rmtree(self.workdir, ignore_errors=True)


@contextlib.contextmanager
def services_for(
    extra_env: dict[str, str], backend: Path | None = None
) -> Iterator[dict[str, str]]:
    """The environment that puts one instance on the backends this run asked for."""
    with contextlib.ExitStack() as stack:
        env: dict[str, str] = {}
        if DATABASE == "postgres" and not _brings_own_database(extra_env):
            use_template = backend is not None and not any(
                name in extra_env for name in SKIP_PG_TEMPLATE_KEYS
            )
            env["DATABASE_URL"] = stack.enter_context(
                postgres_database(template=use_template, backend=backend)
            )
        if REDIS and not any(name in extra_env for name in REDIS_SETTINGS):
            env["REDIS_URL"] = stack.enter_context(redis_server())
            env["WEBSOCKET_MANAGER"] = "redis"
        yield env


def write_rows(instance, statement: str, rows: list[dict]) -> None:
    """Run one write statement with `:name` parameters on the instance's own database."""
    import sqlalchemy

    options = {"timeout": 30} if instance.database_url.startswith("sqlite") else {}
    engine = sqlalchemy.create_engine(instance.database_url, connect_args=options)
    try:
        with engine.begin() as connection:
            connection.execute(sqlalchemy.text(statement), rows)
    finally:
        engine.dispose()


def read_rows(instance, statement: str, parameters: dict | None = None) -> list[dict]:
    """Run one read statement with `:name` parameters on the instance's own database."""
    import sqlalchemy

    engine = sqlalchemy.create_engine(instance.database_url)
    try:
        with engine.connect() as connection:
            result = connection.execute(sqlalchemy.text(statement), parameters or {})
            return [dict(row._mapping) for row in result]
    finally:
        engine.dispose()
