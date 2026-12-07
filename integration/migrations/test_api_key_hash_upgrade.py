"""Journey: plaintext API keys from earlier releases are hashed on upgrade and keep working.

Commit d1de80a59 (migration `3b7e1c9a5f20`) stops storing plaintext API keys: every existing `sk-`
row in `api_key` is replaced with its SHA-256 hex digest and a masked `hint` (`sk-…<last4>`) in
`data`, preserving any fields already in `data`. Rows that are already hashed are left untouched.

Pre-upgrade v0.13.4 data sets on SQLite and Postgres are seeded before boot with plaintext `sk-`
keys whose `data` is `NULL`, `{}` or `{"note": "keep"}`, alongside one already-hashed row. After
the checkout boots and upgrades them, no plaintext `sk-` value remains in `api_key.key`, each row
holds the expected SHA-256 digest and `data.hint` with prior `data` fields intact, the original
plaintext keys still authenticate over `Authorization: Bearer` and `x-api-key`, presenting the
stored SHA-256 digest as a key is refused with 401, `GET /api/v1/auths/api_key` returns only the
hint, and restarting the server (a second upgrade) leaves the hashes untouched and every key still
working.

Discriminates: passes on dev d1de80a59 on SQLite and Postgres; in a scratch backend copy whose
`3b7e1c9a5f20` upgrade is a no-op, the DB check, auth checks and hint checks all fail on SQLite.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Iterator

import httpx
import pytest
import sqlalchemy

from harness.prepared_data import ReleaseData, manual_alembic, release_data, serving
from harness.upgraded_release import DATA_SETS

pytestmark = [
    pytest.mark.journey,
    pytest.mark.slow,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.backend_invariant,
]

OWN_ACCOUNT = "/api/v1/users/user/status"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"

# Fixed synthetic keys seeded into the pre-upgrade release databases.
SEEDED_KEYS = {
    "admin": {
        "plaintext": "sk-0123456789abcdef0123456789ab1111",
        "data": None,
        "prehashed": False,
    },
    "alice": {
        "plaintext": "sk-fedcba9876543210fedcba9876542222",
        "data": {"note": "keep"},
        "prehashed": False,
    },
    "bob": {
        "plaintext": "sk-abcdef0123456789abcdef0123453333",
        "data": {},
        "prehashed": False,
    },
    "carol": {
        "plaintext": "sk-99887766554433221100aabbccdd4444",
        "data": {"note": "prehashed"},
        "prehashed": True,
    },
}

DATA_SET_PARAMS = [
    pytest.param("v0.13.4-sqlite", id="v0.13.4-sqlite"),
    pytest.param("v0.13.4-postgres", marks=pytest.mark.requires_postgres, id="v0.13.4-postgres"),
]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _hint(api_key: str) -> str:
    return f"{api_key[:3]}…{api_key[-4:]}"


def _parse_json(value):
    return json.loads(value) if isinstance(value, str) else value


def _api_key_rows(database_url: str) -> dict[str, dict]:
    engine = sqlalchemy.create_engine(database_url)
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                sqlalchemy.text("SELECT id, user_id, key, data FROM api_key")
            ).mappings()
            return {
                row["user_id"]: {
                    "id": row["id"],
                    "key": row["key"],
                    "data": _parse_json(row["data"]),
                }
                for row in rows
            }
    finally:
        engine.dispose()


def _seed_pre_upgrade_api_keys(release: ReleaseData) -> None:
    api_key_table = sqlalchemy.table(
        "api_key",
        sqlalchemy.column("id", sqlalchemy.Text()),
        sqlalchemy.column("user_id", sqlalchemy.Text()),
        sqlalchemy.column("key", sqlalchemy.Text()),
        sqlalchemy.column("data", sqlalchemy.JSON()),
        sqlalchemy.column("created_at", sqlalchemy.BigInteger()),
        sqlalchemy.column("updated_at", sqlalchemy.BigInteger()),
    )
    now = int(time.time())
    rows = []
    for who, spec in SEEDED_KEYS.items():
        user_id = release.manifest["accounts"][who]["id"]
        plaintext = spec["plaintext"]
        if spec["prehashed"]:
            stored_key = _sha256(plaintext)
            stored_data = {**(spec["data"] or {}), "hint": _hint(plaintext)}
        else:
            stored_key = plaintext
            stored_data = spec["data"]
        rows.append(
            {
                "id": f"key_{user_id}",
                "user_id": user_id,
                "key": stored_key,
                "data": stored_data,
                "created_at": now,
                "updated_at": now,
            }
        )

    engine = sqlalchemy.create_engine(release.database_url)
    try:
        with engine.begin() as connection:
            connection.execute(sqlalchemy.insert(api_key_table), rows)
    finally:
        engine.dispose()


def _sign_in(base_url: str, account: dict) -> str:
    signed_in = httpx.post(
        f"{base_url}/api/v1/auths/signin",
        json={"email": account["email"], "password": account["password"]},
        timeout=60.0,
    )
    assert signed_in.status_code == 200, f"{account['email']} cannot sign in: {signed_in.text}"
    return signed_in.json()["token"]


def _enable_api_keys(base_url: str, admin_token: str) -> None:
    headers = {"Authorization": f"Bearer {admin_token}"}
    with httpx.Client(base_url=base_url, headers=headers, timeout=60.0) as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(
            ADMIN_CONFIG,
            json={
                **current.json(),
                "ENABLE_API_KEYS": True,
                "ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS": False,
            },
        )
        assert saved.status_code == 200, saved.text
        permissions = client.get(DEFAULT_PERMISSIONS)
        permissions.raise_for_status()
        updated = permissions.json()
        updated["features"]["api_keys"] = True
        saved_perms = client.post(DEFAULT_PERMISSIONS, json=updated)
        assert saved_perms.status_code == 200, saved_perms.text


@dataclass
class UpgradedKeys:
    name: str
    release: ReleaseData
    rows_after_upgrade: dict[str, dict]
    rows_after_restart: dict[str, dict]
    base_url: str
    tokens: dict[str, str]


@pytest.fixture(scope="module", params=DATA_SET_PARAMS)
def upgraded(request, tmp_path_factory) -> Iterator[UpgradedKeys]:
    name = request.param
    root = tmp_path_factory.mktemp(f"apikey-upgrade-{name}")
    with release_data(DATA_SETS / f"{name}.tar.gz", root) as release:
        _seed_pre_upgrade_api_keys(release)
        boot_settings = {"WEBUI_AUTH": "true", **release.settings}

        # First boot runs the 3b7e1c9a5f20 upgrade migration on the pre-0.14.0 data.
        with serving(release.data_dir, boot_settings) as first_boot:
            admin_token = _sign_in(first_boot.base_url, release.manifest["accounts"]["admin"])
            _enable_api_keys(first_boot.base_url, admin_token)
        rows_after_upgrade = _api_key_rows(release.database_url)

        # A manual re-run of `alembic upgrade head` must be a no-op.
        re_upgraded = manual_alembic(
            release.data_dir, "upgrade", "head", database_url=release.database_url
        )
        assert re_upgraded.returncode == 0, re_upgraded.stderr[-3000:]

        # Second boot verifies restart idempotency and serves the remaining HTTP assertions.
        with serving(release.data_dir, boot_settings) as restarted:
            rows_after_restart = _api_key_rows(release.database_url)
            tokens = {
                who: _sign_in(restarted.base_url, release.manifest["accounts"][who])
                for who in SEEDED_KEYS
            }
            yield UpgradedKeys(
                name=name,
                release=release,
                rows_after_upgrade=rows_after_upgrade,
                rows_after_restart=rows_after_restart,
                base_url=restarted.base_url,
                tokens=tokens,
            )


def test_upgrade_hashes_plaintext_keys_and_preserves_existing_data(upgraded: UpgradedKeys):
    rows = upgraded.rows_after_upgrade
    accounts = upgraded.release.manifest["accounts"]

    assert len(rows) == len(SEEDED_KEYS)
    assert all(not row["key"].startswith("sk-") for row in rows.values()), (
        f"plaintext sk- key left in api_key table on {upgraded.name}: {rows}"
    )

    for who, spec in SEEDED_KEYS.items():
        user_id = accounts[who]["id"]
        plaintext = spec["plaintext"]
        row = rows[user_id]
        assert row["key"] == _sha256(plaintext), (
            f"{who} key on {upgraded.name} was not hashed to sha256: {row['key']!r}"
        )
        expected_data = {**(spec["data"] or {}), "hint": _hint(plaintext)}
        assert row["data"] == expected_data, (
            f"{who} data on {upgraded.name} lost or mangled fields: {row['data']!r}"
        )


def test_restarting_after_upgrade_keeps_hashes_and_data_unchanged(upgraded: UpgradedKeys):
    assert upgraded.rows_after_restart == upgraded.rows_after_upgrade, (
        f"restart modified api_key rows on {upgraded.name}: "
        f"before={upgraded.rows_after_upgrade}, after={upgraded.rows_after_restart}"
    )


def test_upgraded_plaintext_keys_still_authenticate_via_bearer_and_x_api_key(
    upgraded: UpgradedKeys,
):
    accounts = upgraded.release.manifest["accounts"]
    for who, spec in SEEDED_KEYS.items():
        plaintext = spec["plaintext"]
        expected_id = accounts[who]["id"]

        bearer = httpx.get(
            f"{upgraded.base_url}{OWN_ACCOUNT}",
            headers={"Authorization": f"Bearer {plaintext}"},
            timeout=30.0,
        )
        assert bearer.status_code == 200, f"{who} Bearer auth failed: {bearer.text}"
        assert bearer.json()["id"] == expected_id

        custom = httpx.get(
            f"{upgraded.base_url}{OWN_ACCOUNT}",
            headers={"x-api-key": plaintext},
            timeout=30.0,
        )
        assert custom.status_code == 200, f"{who} x-api-key auth failed: {custom.text}"
        assert custom.json()["id"] == expected_id


def test_stored_sha256_digest_is_refused_as_an_api_key(upgraded: UpgradedKeys):
    for who, spec in SEEDED_KEYS.items():
        digest = _sha256(spec["plaintext"])

        bearer = httpx.get(
            f"{upgraded.base_url}{OWN_ACCOUNT}",
            headers={"Authorization": f"Bearer {digest}"},
            timeout=30.0,
        )
        assert bearer.status_code == 401, (
            f"{who} stored sha256 digest was accepted via Bearer: {bearer.status_code}"
        )

        custom = httpx.get(
            f"{upgraded.base_url}{OWN_ACCOUNT}",
            headers={"x-api-key": digest},
            timeout=30.0,
        )
        assert custom.status_code == 401, (
            f"{who} stored sha256 digest was accepted via x-api-key: {custom.status_code}"
        )


def test_get_api_key_returns_only_the_hint_after_upgrade(upgraded: UpgradedKeys):
    for who, spec in SEEDED_KEYS.items():
        plaintext = spec["plaintext"]
        digest = _sha256(plaintext)
        expected_hint = _hint(plaintext)

        response = httpx.get(
            f"{upgraded.base_url}/api/v1/auths/api_key",
            headers={"Authorization": f"Bearer {upgraded.tokens[who]}"},
            timeout=30.0,
        )
        assert response.status_code == 200, (
            f"{who} GET /api/v1/auths/api_key failed: {response.text}"
        )
        shown = response.json()["api_key"]
        assert shown == expected_hint, f"{who} expected hint {expected_hint!r}, got {shown!r}"
        assert shown != plaintext
        assert shown != digest
