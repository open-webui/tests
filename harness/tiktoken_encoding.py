"""The tiktoken encoding the instance counts tokens with, when it is there without a download.

The instance inherits this process's environment, so the BPE file it loads for
`TIKTOKEN_ENCODING_NAME` is the one this process finds in its cache. A test that makes the instance
count tokens skips when that file is missing and may not be downloaded.
"""

from __future__ import annotations

import os

import pytest

DEAD_PROXY = "http://127.0.0.1:9"


def _load_offline(encoding_name: str):
    import tiktoken

    with pytest.MonkeyPatch.context() as patch:
        for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            patch.setenv(name, DEAD_PROXY)
        for name in ("NO_PROXY", "no_proxy"):
            patch.delenv(name, raising=False)
        try:
            return tiktoken.get_encoding(encoding_name)
        except OSError:  # the download, refused by the dead proxy
            return None


def require_default_encoding():
    """The instance's default encoding; skips the test when its BPE file is not cached."""
    encoding_name = os.environ.get("TIKTOKEN_ENCODING_NAME", "cl100k_base")
    encoding = _load_offline(encoding_name)
    if encoding is None:
        pytest.skip(f"the {encoding_name} BPE file is not cached and may not be downloaded")
    return encoding
