# SPDX-License-Identifier: Apache-2.0
# https://www.apache.org/licenses/LICENSE-2.0
"""Experiment selections normalize ``env_ids`` with ``escape_eid``.

``ExperimentLogHandler`` stores a run under its escaped id, so ``cifar10/run1``
is saved as ``cifar10_run1``. The hparams and compare selectors used to pass
``env_ids`` through raw, so a slash-separated name selected nothing in
``mode="both"``, never matched a live update, and was not de-duplicated against
its own escaped form.
"""

import pytest

from visdom.data_model import JSONStore
from visdom.experiments import ExperimentStore
from visdom.experiments.live import resolve_targets
from visdom.server.handlers.experiments_handler import ExperimentHparamsHandler
from visdom.server.handlers.web_handlers import ExperimentCompareHandler

pytestmark = pytest.mark.unit

RAW = "cifar10/run1"
ESCAPED = "cifar10_run1"


@pytest.fixture
def seeded_store(tmp_path):
    """An ExperimentStore holding one run logged under its escaped id."""
    store = ExperimentStore(JSONStore(str(tmp_path)))
    store.log_experiment(ESCAPED, params={"lr": 0.01})
    store.log_metric(ESCAPED, "acc", 0.92)
    return store


def test_resolve_spec_normalizes_and_dedupes_env_ids():
    spec = ExperimentHparamsHandler._resolve_spec(None, [RAW, ESCAPED], "env_ids")
    assert spec["env_ids"] == [ESCAPED]


def test_hparams_both_mode_selects_the_run_named_with_a_slash(seeded_store):
    spec = ExperimentHparamsHandler._resolve_spec("lr < 0.1", [RAW], "both")
    selected = ExperimentHparamsHandler._select(seeded_store, spec)
    assert [experiment.env_id for experiment in selected] == [ESCAPED]


def test_hparams_env_ids_mode_dedupes_raw_and_escaped(seeded_store):
    spec = ExperimentHparamsHandler._resolve_spec(None, [RAW, ESCAPED], "env_ids")
    selected = ExperimentHparamsHandler._select(seeded_store, spec)
    assert [experiment.env_id for experiment in selected] == [ESCAPED]


def test_live_update_targets_a_pane_named_with_a_slash():
    spec = ExperimentHparamsHandler._resolve_spec(None, [RAW], "env_ids")
    state = {"dashboard": {"jsons": {"p1": {"type": "hparams", "hparams": spec}}}}
    assert resolve_targets(state, {ESCAPED}) == [("dashboard", "p1")]


def test_compare_require_env_ids_normalizes_and_dedupes():
    got = ExperimentCompareHandler._require_env_ids({"env_ids": [RAW, ESCAPED]})
    assert got == [ESCAPED]
