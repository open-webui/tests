"""Regression: a Local machine never starts where `ps` is missing, as in the official Docker image.

open-webui issue #35615: adding a Local (Experimental) machine installs Open Terminal and starts
it, but the setup waits for a server it cannot see and fails after about 30 seconds with "server
did not come up". The Docker images (Debian slim) ship no `ps`, and the machine's start and stop
scripts found their own server only through it. A remote machine on a minimal system without
procps fails the same way.

The instance runs with a PATH holding every command of the runner except `ps` and a HOME of its
own, so the machine installs into a scratch folder. The test adds the machine as the admin panel
does, waits for it to be listed, runs a command on it, restarts it, runs a command again and
removes it. Removing it must leave no Open Terminal server behind. The install downloads uv,
Python and Open Terminal like a real one.

Discriminates: fails on dev f1bcf9369 (the setup ends with "start.sh: server did not come up" and
the machine is never listed); passes with the start and stop scripts reading /proc when `ps` is
missing.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path

import pytest

from harness.instance import LaunchedInstance

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

INSTALL_SECONDS = 600


def path_without_ps(folder: Path) -> str:
    """A folder linking every command on PATH except ps, like a system without procps."""
    folder.mkdir()
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not os.path.isdir(directory):
            continue
        for name in os.listdir(directory):
            command = os.path.join(directory, name)
            link = folder / name
            if name == "ps" or link.exists() or not os.access(command, os.X_OK):
                continue
            link.symlink_to(command)
    assert shutil.which("ps", path=str(folder)) is None
    return str(folder)


def servers_on(socket_path: str) -> list[int]:
    """Open Terminal servers bound to this socket, read from /proc like a system without ps."""
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if f"open-terminal run --ipc {socket_path}" in args:
            pids.append(int(entry.name))
    return pids


@pytest.fixture(scope="module")
def home(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("home")


@pytest.fixture(scope="module")
def instance(instance_with, tmp_path_factory, home) -> LaunchedInstance:
    bin_folder = tmp_path_factory.mktemp("path") / "bin"
    return instance_with({"PATH": path_without_ps(bin_folder), "HOME": str(home)})


def run(client, machine_id: str, command: str) -> dict:
    response = client.post(
        f"/api/v1/machines/{machine_id}/execute", params={"wait": 30}, json={"command": command}
    )
    assert response.status_code == 200, (
        f"running a command on the machine: HTTP {response.status_code} {response.text}"
    )
    return response.json()


def test_a_local_machine_starts_runs_restarts_and_stops_without_ps(instance, home):
    machine_id = f"m_{uuid.uuid4().hex[:8]}"
    socket_path = str(home / ".open-webui" / machine_id / "run" / "api.sock")
    log_offset = instance.log_size()

    with instance.client() as client:
        try:
            added = client.post("/api/v1/machines/local", json={"id": machine_id, "name": "Local"})
            assert added.status_code == 200, (
                f"adding a Local machine: HTTP {added.status_code} {added.text}"
            )

            deadline = time.monotonic() + INSTALL_SECONDS
            while True:
                listed = [
                    machine
                    for machine in client.get("/api/v1/machines/").json()
                    if machine["id"] == machine_id
                ]
                if listed:
                    break
                log = instance.log_since(log_offset)
                if f"Provisioning {machine_id} failed" in log:
                    pytest.fail(
                        f"the Local machine did not start without ps (#35615):\n{log[-3000:]}"
                    )
                assert time.monotonic() < deadline, (
                    "the Local machine was not listed after its setup"
                )
                time.sleep(2)
            assert listed[0]["name"] == "Local"

            result = run(client, machine_id, "echo started-without-ps")
            assert result["exit_code"] == 0, result
            assert "started-without-ps" in "".join(item["data"] for item in result["output"])
            assert len(servers_on(socket_path)) == 1, (
                "the machine should run exactly one Open Terminal server"
            )

            restarted = client.post(f"/api/v1/machines/managed/{machine_id}/restart")
            assert restarted.status_code == 200, (
                f"restarting the machine: HTTP {restarted.status_code} {restarted.text}"
            )
            result = run(client, machine_id, "echo restarted")
            assert "restarted" in "".join(item["data"] for item in result["output"])
            assert len(servers_on(socket_path)) == 1, (
                "a restart should leave exactly one Open Terminal server"
            )

            removed = client.delete(f"/api/v1/machines/managed/{machine_id}")
            assert removed.status_code == 200, (
                f"removing the machine: HTTP {removed.status_code} {removed.text}"
            )
            assert all(
                machine["id"] != machine_id for machine in client.get("/api/v1/machines/").json()
            )
            assert servers_on(socket_path) == [], (
                "removing the machine left its Open Terminal server running"
            )
        finally:
            client.delete(f"/api/v1/machines/managed/{machine_id}", params={"force": True})
            for pid in servers_on(socket_path):
                os.kill(pid, 9)
