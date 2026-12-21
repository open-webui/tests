"""Dependency contract for av (PyAV), what local Whisper's transcripts cannot show.

faster-whisper decodes every recording local Whisper transcribes with PyAV (`av.open` with
`metadata_errors="ignore"`, the audio stream's frames and `AudioResampler` to 16 kHz mono).
That path is driven from outside in integration/deps/test_audio_stack.py on a tiny Whisper
model built on disk. An Ogg and a WAV recording are decoded and transcribed, and a recording
av cannot decode is refused. Two things stay here. The tiny model's words do not depend on
how much audio it heard, so a decode that drops part of the recording shows in no transcript.
And backend/requirements.txt pins av on major 18 (commit 751e344c14, PR #36872), a packaging
concern no request sees. av 16.1.0 dropped the bundled OpenSSL that caused FIPS startup
crashes, and faster-whisper 1.2.1 still passes `metadata_errors="ignore"` which av 19 removed
(#34278).

Discriminates: passes on dev 4a52e9d8e8 (av==18.1.1), fails on 751e344c14~1 (av==14.0.1) and
on a requirements.txt that leaves av unpinned or pins major 15 or 19.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

pytestmark = pytest.mark.depcheck

DIST_NAME = "av"
AUDIO_FREQ = 440


def _wav_bytes(rate: int, seconds: int) -> io.BytesIO:
    """A mono 16-bit PCM WAV of a 440 Hz sine, in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        samples = (
            int(1000 * math.sin(2 * math.pi * AUDIO_FREQ * index / rate))
            for index in range(rate * seconds)
        )
        writer.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    buffer.seek(0)
    return buffer


def _pinned_version(requirements_txt: Path, dist_name: str) -> Version:
    """The exact `==` pin of `dist_name` in a requirements file, parsed as pip reads it."""
    for line in requirements_txt.read_text(encoding="utf-8").splitlines():
        spec = line.split("#", 1)[0].strip()
        if not spec or spec.startswith("-"):
            continue
        try:
            requirement = Requirement(spec)
        except InvalidRequirement:
            continue  # a URL or an option line, never a pin by name
        if canonicalize_name(requirement.name) != canonicalize_name(dist_name):
            continue
        exact = [pin.version for pin in requirement.specifier if pin.operator in ("==", "===")]
        assert exact, f"{dist_name} is not pinned exactly in requirements.txt: {spec!r}"
        return Version(exact[0])
    raise AssertionError(f"{dist_name} is not in requirements.txt")


def test_version_is_pinned_major(open_webui_backend):
    """The backend pins av on major 18 for FIPS safety and faster-whisper 1.2.1 compatibility."""
    pinned = _pinned_version(open_webui_backend / "requirements.txt", DIST_NAME)
    assert pinned.major == 18, (
        f"av is pinned at {pinned} in requirements.txt, expected major 18 "
        "(16.1.0 dropped the bundled OpenSSL FIPS crash and faster-whisper 1.2.1 "
        "breaks on av 19, #34278, #36872)"
    )


def test_decoded_sample_count_matches_input(depcheck):
    """Decoding with faster-whisper's av.open options yields every encoded sample."""
    mod = depcheck.load("av")
    rate, seconds = 8000, 1
    with mod.open(_wav_bytes(rate, seconds), mode="r", metadata_errors="ignore") as container:
        total = sum(frame.samples for frame in container.decode(audio=0))
    assert total == rate * seconds, f"decoded {total} samples, expected {rate * seconds}"
