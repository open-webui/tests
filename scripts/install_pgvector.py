"""Build and install pgvector 0.8.7 into the embedded pgserver installation.

pgserver 0.1.4 ships PostgreSQL 16.2 with pgvector 0.6.2, while Open WebUI requires
pgvector 0.8 or newer. This script compiles pgvector against pgserver's own pg_config
and installs the updated shared library and extension SQL files in place.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PGVECTOR_VERSION = "0.8.7"
PGVECTOR_URL = f"https://github.com/pgvector/pgvector/archive/refs/tags/v{PGVECTOR_VERSION}.tar.gz"
PGVECTOR_SHA256 = "cac0b10c360f05b2d521200105ba3697e773d4cd3731f5a915a7e37ebe0bea85"
MIN_VERSION = (0, 8)
VERSION_RE = re.compile(r"default_version\s*=\s*'([^']+)'")


def _installed_version(pginstall: Path) -> tuple[int, ...] | None:
    control = pginstall / "share" / "postgresql" / "extension" / "vector.control"
    if not control.is_file():
        return None
    match = VERSION_RE.search(control.read_text(encoding="utf-8"))
    if not match:
        return None
    parts = [int(part) for part in match.group(1).split(".") if part.isdigit()]
    return tuple(parts) if parts else None


def _download_tarball(destination: Path) -> None:
    with urllib.request.urlopen(PGVECTOR_URL, timeout=30) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PGVECTOR_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {PGVECTOR_URL}: expected {PGVECTOR_SHA256}, got {digest}"
        )
    destination.write_bytes(payload)


def _extract_tarball(archive: Path, target: Path) -> Path:
    resolved_target = target.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (resolved_target / member.name).resolve()
            if not member_path.is_relative_to(resolved_target):
                raise RuntimeError(f"refusing path outside target directory: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(resolved_target, filter="data")
        else:
            tar.extractall(resolved_target)
    source_dir = resolved_target / f"pgvector-{PGVECTOR_VERSION}"
    if not source_dir.is_dir():
        raise RuntimeError(f"expected extracted directory {source_dir}")
    return source_dir


def install_pgvector() -> None:
    import pgserver

    pginstall = Path(pgserver.__file__).resolve().parent / "pginstall"
    installed = _installed_version(pginstall)
    if installed is not None and installed[:2] >= MIN_VERSION:
        version_text = ".".join(str(part) for part in installed)
        print(f"pgvector {version_text} already installed in {pginstall}")
        return

    pg_config = pginstall / "bin" / "pg_config"
    if not pg_config.is_file():
        raise RuntimeError(f"pg_config not found in {pginstall}")

    jobs = str(os.cpu_count() or 1)
    with tempfile.TemporaryDirectory(prefix="pgvector-build-") as tmp:
        tmp_path = Path(tmp)
        archive = tmp_path / f"pgvector-{PGVECTOR_VERSION}.tar.gz"
        _download_tarball(archive)
        source_dir = _extract_tarball(archive, tmp_path)

        # OPTFLAGS="" disables -march=native so the extension stays portable across CPUs.
        subprocess.run(
            ["make", "-C", str(source_dir), f"-j{jobs}", f"PG_CONFIG={pg_config}", "OPTFLAGS="],
            check=True,
        )
        subprocess.run(
            ["make", "-C", str(source_dir), f"PG_CONFIG={pg_config}", "install"],
            check=True,
        )

    updated = _installed_version(pginstall)
    if updated is None or updated[:2] < MIN_VERSION:
        raise RuntimeError(f"pgvector upgrade did not update {pginstall} (found {updated})")
    version_text = ".".join(str(part) for part in updated)
    print(f"Installed pgvector {version_text} into {pginstall}")


if __name__ == "__main__":
    install_pgvector()
