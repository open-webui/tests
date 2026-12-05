"""Regression: replicas that start together on one database all come up while settings are missing.

open-webui#35740. When an instance starts, it writes every setting its database does not hold
yet. That covers the defaults a new release adds and, once `ENABLE_PERSISTENT_CONFIG` is switched
on, all of them, including the image connections the startup moves over from the old image
settings. Replicas that started together read the same missing settings and each wrote them, so
all but the first failed on the duplicate and stopped during startup. The docs scale with replicas
of one worker each on one Postgres and one Redis, and roll a release out to every replica at once,
so the whole fleet starts together.

Each round starts the replicas on a database without any setting, as a fleet that ran with
`ENABLE_PERSISTENT_CONFIG` off leaves it, with the setting now on. Several instances on SQLite are
no supported setup and have no test.

Discriminates: passes on dev 22fbeabe5 with the fix, fails on dev 22fbeabe5 in the first round
(a replica stops with "duplicate key value violates unique constraint"). With only the defaults
and the renamed settings written safely, a replica still stops on the image connections setting.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import sqlalchemy

from harness import backends
from harness.prepared_data import BootOutcome, boot_until_settled, run_sql

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

REPLICAS = 4
ROUNDS = 3


def _start_together(data_dirs: list[Path], settings: dict[str, str]) -> list[BootOutcome]:
    for data_dir in data_dirs:
        data_dir.mkdir()
    with ThreadPoolExecutor(max_workers=len(data_dirs)) as pool:
        boots = [
            pool.submit(boot_until_settled, data_dir, 180.0, settings) for data_dir in data_dirs
        ]
        return [boot.result() for boot in boots]


def _stored_settings(database_url: str) -> int:
    engine = sqlalchemy.create_engine(database_url)
    try:
        with engine.connect() as connection:
            return connection.execute(sqlalchemy.text("SELECT count(*) FROM config")).scalar_one()
    finally:
        engine.dispose()


def test_every_replica_starts_when_they_start_together_on_missing_settings(tmp_path):
    with backends.postgres_database() as database_url, backends.redis_server() as redis_url:
        settings = {
            "DATABASE_URL": database_url,
            "REDIS_URL": redis_url,
            "WEBSOCKET_MANAGER": "redis",
        }
        (tmp_path / "first").mkdir()
        first = boot_until_settled(tmp_path / "first", settings=settings)
        assert first.healthy, f"the first instance did not start:\n{first.log[-3000:]}"
        settings_count = _stored_settings(database_url)
        assert settings_count > 0, "the first instance stored no settings"

        for round_number in range(1, ROUNDS + 1):
            run_sql(database_url, "DELETE FROM config", {})
            data_dirs = [tmp_path / f"round-{round_number}-replica-{n}" for n in range(REPLICAS)]
            outcomes = _start_together(data_dirs, settings)

            stopped = [outcome for outcome in outcomes if not outcome.healthy]
            assert not stopped, (
                f"round {round_number}: {len(stopped)} of {REPLICAS} replicas started together "
                f"stopped during startup instead of serving (open-webui#35740):\n"
                f"{stopped[0].log[-3000:]}"
            )
            stored = _stored_settings(database_url)
            assert stored == settings_count, (
                f"round {round_number}: the replicas stored {stored} settings instead of the "
                f"{settings_count} the first instance stored (open-webui#35740)"
            )
