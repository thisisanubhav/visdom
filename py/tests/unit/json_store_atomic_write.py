# SPDX-License-Identifier: Apache-2.0
# https://www.apache.org/licenses/LICENSE-2.0
"""``JSONStore._atomic_write`` must survive a shared folder and keep file modes.

Two servers pointed at one ``env_path`` used to stage into the same
``<path>.tmp``, so a save could clobber another's half-written file or raise
``FileNotFoundError`` when the shared temp was renamed away first. A save also
rewrote the mode of the file it replaced, re-widening a ``chmod 600`` env to the
``644`` of a fresh write.
"""

import json
import os
import stat

import pytest

from visdom.data_model import json_store as json_store_module
from visdom.data_model import JSONStore

pytestmark = pytest.mark.unit


def _read(path):
    with open(path) as fn:
        return json.load(fn)


def test_atomic_write_uses_a_distinct_temp_file_per_call(env_path, monkeypatch):
    """No two writes stage into the same temp name (the shared-folder race)."""
    store = JSONStore(env_path)
    path = os.path.join(env_path, "main.json")

    staged = []
    real_replace = json_store_module.os.replace

    def record(src, dst):
        staged.append(src)
        return real_replace(src, dst)

    monkeypatch.setattr(json_store_module.os, "replace", record)
    store._atomic_write(path, '{"n": 1}')
    store._atomic_write(path, '{"n": 2}')

    assert len(staged) == 2
    assert staged[0] != staged[1]
    # Nothing is left staged behind once each replace has run.
    assert not any(os.path.exists(tmp) for tmp in staged)
    assert _read(path) == {"n": 2}


def test_atomic_write_survives_a_competing_writer_on_the_same_path(
    env_path, monkeypatch
):
    """A second server finishing mid-write must not break our save."""
    store = JSONStore(env_path)
    other = JSONStore(env_path)
    path = os.path.join(env_path, "main.json")

    real_replace = json_store_module.os.replace
    state = {"competed": False}

    def replace_with_competitor(src, dst):
        # Right before our rename, a second server completes its own atomic
        # write to the same destination. With a shared ``<path>.tmp`` this
        # consumed the temp we were about to rename; with a per-write name it
        # cannot touch ours.
        if dst == path and not state["competed"]:
            state["competed"] = True
            other._atomic_write(path, '{"writer": "other"}')
        return real_replace(src, dst)

    monkeypatch.setattr(json_store_module.os, "replace", replace_with_competitor)
    store._atomic_write(path, '{"writer": "ours"}')

    assert state["competed"]
    # Our rename completed, the file is whole JSON, and the last writer wins.
    assert _read(path) == {"writer": "ours"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX file-mode semantics")
def test_atomic_write_preserves_the_replaced_files_permissions(env_path):
    """A locked-down env keeps its mode across the next save."""
    store = JSONStore(env_path)
    path = os.path.join(env_path, "main.json")

    store._atomic_write(path, '{"n": 1}')
    os.chmod(path, 0o600)
    store._atomic_write(path, '{"n": 2}')

    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert _read(path) == {"n": 2}


def test_atomic_write_leaves_no_temp_file_when_the_write_fails(env_path, monkeypatch):
    """A failed replace cleans up its staged file instead of littering."""
    store = JSONStore(env_path)
    path = os.path.join(env_path, "main.json")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(json_store_module.os, "replace", boom)
    with pytest.raises(OSError):
        store._atomic_write(path, '{"n": 1}')

    leftovers = [name for name in os.listdir(env_path) if name.endswith(".tmp")]
    assert leftovers == []
