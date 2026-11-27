# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Unit tests for the ascend_store HBM-only degradation wiring.

store_failure_policy=hbm_only degrades the AscendStore pool to HBM-only once
the sending thread quiesces: the worker reports store_unavailable through
AscendStoreKVConnectorWorkerMetadata, and the scheduler latches _degraded so
lookups and saves stop touching the external store.
"""

import os
import threading
import unittest
from unittest.mock import MagicMock, patch

import vllm.envs as envs

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreSendingThread,
    QuiescedStoreError,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import (
    KVPoolScheduler,
    resolve_store_failure_policy,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

# Ascend ships load_async=False (sync loads). The store fallback does not
# depend on how loads are issued, so the default shape is a supported mode.
_SUPPORTED_MODE = {"use_layerwise": False, "tp_mismatch": False}
# Rollback switch read from the process environment (vLLM 0.32 images do not
# register it in vllm.envs, so the resolver must not depend on that module).
_ENV_VAR = "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE"


class TestResolveStoreFailurePolicy(unittest.TestCase):
    """The policy derivation must match the vLLM-side precedence."""

    def setUp(self):
        self._had_env_attr = hasattr(envs, "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE")
        if self._had_env_attr:
            self._env_attr = envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE
        # Keep the process environment deterministic regardless of the caller.
        self._process_env = os.environ.pop(_ENV_VAR, None)

    def tearDown(self):
        if self._had_env_attr:
            envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE = self._env_attr
        elif hasattr(envs, "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE"):
            del envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE
        if self._process_env is not None:
            os.environ[_ENV_VAR] = self._process_env
        else:
            os.environ.pop(_ENV_VAR, None)

    def _set_env(self, value):
        envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE = value

    def _del_env(self):
        if hasattr(envs, "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE"):
            del envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE

    def test_explicit_extra_config_overrides_env(self):
        self._set_env(False)
        self.assertTrue(resolve_store_failure_policy({"store_failure_policy": "hbm_only"}, **_SUPPORTED_MODE))
        self._set_env(True)
        self.assertFalse(resolve_store_failure_policy({"store_failure_policy": "preserve"}, **_SUPPORTED_MODE))

    def test_env_zero_selects_preserve(self):
        self._set_env(False)
        self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_env_one_and_unregistered_env_select_hbm_only(self):
        self._set_env(True)
        self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        # An unpatched vLLM does not register the variable; the built-in
        # hbm_only default must be kept instead of crashing.
        self._del_env()
        self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_invalid_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "store_failure_policy"):
            resolve_store_failure_policy({"store_failure_policy": "bogus"}, **_SUPPORTED_MODE)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.logger")
    def test_sync_load_mode_does_not_warn_about_missing_fallback(self, mocked_logger: MagicMock):
        # The old guard treated the shipped default (load_async=False) as an
        # unsupported mode, logged this warning and returned preserve, which is
        # what made "the default degrades to HBM-only" untrue.
        self._set_env(True)
        self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        mocked_logger.warning.assert_not_called()

    def test_explicit_hbm_only_in_unsupported_mode_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "non-layerwise"):
            resolve_store_failure_policy(
                {"store_failure_policy": "hbm_only"},
                use_layerwise=True,
                tp_mismatch=False,
            )
        with self.assertRaisesRegex(ValueError, "matched TP"):
            resolve_store_failure_policy(
                {"store_failure_policy": "hbm_only"},
                use_layerwise=False,
                tp_mismatch=True,
            )

    def test_defaulted_hbm_only_in_unsupported_mode_keeps_preserve(self):
        self._set_env(True)
        for flags in (
            {"use_layerwise": True, "tp_mismatch": False},
            {"use_layerwise": False, "tp_mismatch": True},
        ):
            self.assertFalse(resolve_store_failure_policy({}, **flags))

    def test_process_env_zero_selects_preserve_without_vllm_registration(self):
        # vLLM 0.32 (the release shipped in Ascend images) never registers the
        # variable, so the rollback switch must be honoured straight from the
        # process environment.
        self._del_env()
        with patch.dict(os.environ, {_ENV_VAR: "0"}):
            self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_process_env_false_selects_preserve(self):
        self._del_env()
        for value in ("false", "FALSE", " 0 "):
            with patch.dict(os.environ, {_ENV_VAR: value}):
                self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_process_env_one_selects_hbm_only_without_vllm_registration(self):
        self._del_env()
        with patch.dict(os.environ, {_ENV_VAR: "1"}):
            self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_process_env_true_selects_hbm_only(self):
        self._del_env()
        with patch.dict(os.environ, {_ENV_VAR: "true"}):
            self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_process_env_takes_precedence_over_vllm_envs(self):
        # The t13 regression: a patched vllm.envs reported True while the
        # operator set the switch to 0, so degradation still happened.
        self._set_env(True)
        with patch.dict(os.environ, {_ENV_VAR: "0"}):
            self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    def test_invalid_process_env_value_is_rejected(self):
        self._del_env()
        with patch.dict(os.environ, {_ENV_VAR: "maybe"}), self.assertRaisesRegex(ValueError, _ENV_VAR):
            resolve_store_failure_policy({}, **_SUPPORTED_MODE)

    def test_blank_process_env_value_is_treated_as_unset(self):
        # ``export VAR=$(...)`` is a common way to end up with an empty value;
        # it must fall back silently instead of stopping the connector.
        self._del_env()
        for value in ("", "   "):
            with patch.dict(os.environ, {_ENV_VAR: value}):
                self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        # The fallback also honours the value registered in vllm.envs.
        self._set_env(False)
        for value in ("", "   "):
            with patch.dict(os.environ, {_ENV_VAR: value}):
                self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.logger")
    def test_resolution_logs_effective_policy_and_source(self, mocked_logger: MagicMock):
        self._del_env()
        self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "hbm_only",
            "default",
            "",
        )

        self.assertFalse(resolve_store_failure_policy({"store_failure_policy": "preserve"}, **_SUPPORTED_MODE))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "extra_config",
            "",
        )

        with patch.dict(os.environ, {_ENV_VAR: "0"}):
            self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "env",
            "",
        )

        # vllm.envs and the process environment are different sources: only
        # patched vLLM builds register the variable in the env module.
        self._set_env(False)
        self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED_MODE))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "vllm_envs",
            "",
        )

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.logger")
    def test_resolution_logs_fallback_reason_when_hbm_only_is_downgraded(self, mocked_logger: MagicMock):
        # With env=1 the request is hbm_only, but tp_mismatch downgrades it;
        # the INFO line must state the effective policy and why it changed.
        self._del_env()
        with patch.dict(os.environ, {_ENV_VAR: "1"}):
            self.assertFalse(resolve_store_failure_policy({}, use_layerwise=False, tp_mismatch=True))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "env",
            ", fell back from hbm_only: tp_mismatch",
        )

        with patch.dict(os.environ, {_ENV_VAR: "1"}):
            self.assertFalse(resolve_store_failure_policy({}, use_layerwise=True, tp_mismatch=True))
        mocked_logger.info.assert_called_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "env",
            ", fell back from hbm_only: layerwise+tp_mismatch",
        )


class TestStoreWorkerMetadata(unittest.TestCase):
    """AscendStoreKVConnectorWorkerMetadata carries store_unavailability."""

    def test_aggregate_merges_events_and_unavailability(self):
        meta = AscendStoreKVConnectorWorkerMetadata({1: 2}, False)
        other = AscendStoreKVConnectorWorkerMetadata({1: 1, 3: 1}, True)

        merged = meta.aggregate(other)

        self.assertEqual(merged.completed_events, {1: 3, 3: 1})
        self.assertTrue(merged.store_unavailable)

    def test_default_store_unavailable_is_false(self):
        meta = AscendStoreKVConnectorWorkerMetadata({5: 1})

        self.assertFalse(meta.store_unavailable)

    def test_aggregate_keeps_false_when_both_available(self):
        meta = AscendStoreKVConnectorWorkerMetadata({}, False)
        other = AscendStoreKVConnectorWorkerMetadata({7: 2}, False)

        merged = meta.aggregate(other)

        self.assertEqual(merged.completed_events, {7: 2})
        self.assertFalse(merged.store_unavailable)


class TestKVPoolWorkerMetadata(unittest.TestCase):
    """build_connector_worker_meta reports store_unavailable under hbm_only."""

    def _make_sending_thread(
        self, completed: dict[int, int] | None, degraded: bool, hbm_on_failure: bool = True
    ) -> KVCacheStoreSendingThread:
        thread = object.__new__(KVCacheStoreSendingThread)
        thread.completed_events = dict(completed or {})
        thread.completed_events_lock = threading.Lock()
        thread.save_disabled = threading.Event()
        thread._request_submit_lock = threading.Lock()
        thread.hbm_on_failure = hbm_on_failure
        thread._fatal_error = None
        if degraded:
            thread.save_disabled.set()
        return thread

    def _make_worker(self, hbm_on_failure: bool) -> KVPoolWorker:
        worker = object.__new__(KVPoolWorker)
        worker._hbm_on_failure = hbm_on_failure
        return worker

    def test_degraded_store_reports_unavailable_without_events(self):
        worker = self._make_worker(hbm_on_failure=True)
        worker.kv_send_thread = self._make_sending_thread(None, degraded=True)

        meta = worker.build_connector_worker_meta()

        self.assertIsInstance(meta, AscendStoreKVConnectorWorkerMetadata)
        self.assertEqual(meta.completed_events, {})
        self.assertTrue(meta.store_unavailable)

    def test_healthy_store_reports_completed_events(self):
        worker = self._make_worker(hbm_on_failure=True)
        worker.kv_send_thread = self._make_sending_thread({9: 2}, degraded=False)

        meta = worker.build_connector_worker_meta()

        self.assertIsInstance(meta, AscendStoreKVConnectorWorkerMetadata)
        self.assertEqual(meta.completed_events, {9: 2})
        self.assertFalse(meta.store_unavailable)

    def test_healthy_store_without_events_reports_none(self):
        worker = self._make_worker(hbm_on_failure=True)
        worker.kv_send_thread = self._make_sending_thread(None, degraded=False)

        self.assertIsNone(worker.build_connector_worker_meta())

    def test_preserve_mode_does_not_report_unavailability(self):
        worker = self._make_worker(hbm_on_failure=False)
        worker.kv_send_thread = self._make_sending_thread(None, degraded=True)

        self.assertIsNone(worker.build_connector_worker_meta())

    def test_sync_load_mode_reports_unavailability(self):
        # load_async=False is the shipped default; the metadata signal must
        # still reach the scheduler after a store failure.
        worker = self._make_worker(hbm_on_failure=True)
        worker.load_async = False
        worker.kv_send_thread = self._make_sending_thread(None, degraded=True)

        meta = worker.build_connector_worker_meta()

        self.assertIsInstance(meta, AscendStoreKVConnectorWorkerMetadata)
        self.assertTrue(meta.store_unavailable)

    def test_store_failure_does_not_raise_in_sync_load_mode(self):
        # The save fence must complete instead of killing EngineCore, both for
        # async and for the shipped sync-load deployment (load_async=False).
        worker = self._make_worker(hbm_on_failure=True)
        worker.load_async = False
        thread = self._make_sending_thread(None, degraded=True)
        thread._fatal_error = QuiescedStoreError("put failed keys")
        worker.kv_send_thread = thread

        thread.raise_if_failed()

        self.assertTrue(worker.build_connector_worker_meta().store_unavailable)


class TestKVPoolSchedulerDegradation(unittest.TestCase):
    """The scheduler latches _degraded and stops touching the store."""

    def _make_scheduler(self, hbm_on_failure: bool, degraded: bool) -> KVPoolScheduler:
        scheduler = object.__new__(KVPoolScheduler)
        scheduler.load_specs = {}
        scheduler._hbm_on_failure = hbm_on_failure
        scheduler._degraded = degraded
        scheduler.kv_role = "kv_both"
        scheduler.consumer_is_to_load = True
        scheduler.update_finished_recving = MagicMock()
        scheduler._block_pool = None
        return scheduler

    def test_get_num_new_matched_tokens_returns_zero_when_degraded(self):
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=True)
        scheduler._lookup_external_hit_tokens = MagicMock(side_effect=AssertionError("must not be called"))
        request = MagicMock()
        request.request_id = "r1"

        result = scheduler.get_num_new_matched_tokens(request, 0)

        self.assertEqual(result, (0, False))

    def test_get_num_new_matched_tokens_preserves_consumer_gate(self):
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=False)
        scheduler.kv_role = "kv_consumer"
        scheduler.consumer_is_to_load = False
        scheduler._lookup_external_hit_tokens = MagicMock(side_effect=AssertionError("must not be called"))
        request = MagicMock()
        request.request_id = "r2"

        result = scheduler.get_num_new_matched_tokens(request, 0)

        self.assertEqual(result, (0, False))

    def test_update_connector_output_latches_degraded_on_store_unavailable(self):
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=False)
        connector_output = MagicMock()
        connector_output.finished_recving = set()
        connector_output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)

        scheduler.update_connector_output(connector_output)

        self.assertTrue(scheduler._degraded)
        scheduler.update_finished_recving.assert_called_once_with(set())

    def test_update_connector_output_does_not_latch_in_preserve_mode(self):
        scheduler = self._make_scheduler(hbm_on_failure=False, degraded=False)
        connector_output = MagicMock()
        connector_output.finished_recving = set()
        connector_output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)

        scheduler.update_connector_output(connector_output)

        self.assertFalse(scheduler._degraded)

    def test_update_connector_output_ignores_foreign_metadata(self):
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=False)
        connector_output = MagicMock()
        connector_output.finished_recving = set()
        connector_output.kv_connector_worker_meta = MagicMock()

        scheduler.update_connector_output(connector_output)

        self.assertFalse(scheduler._degraded)
        scheduler.update_finished_recving.assert_called_once_with(set())

    def test_sync_load_mode_degrades_and_turns_lookups_into_misses(self):
        # End-to-end shape of the default deployment: sync loads, a failed
        # store reported by the worker, the scheduler latching HBM-only, and
        # the next request scheduled as a plain cache miss (recompute).
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=False)
        scheduler.load_async = False
        connector_output = MagicMock()
        connector_output.finished_recving = set()
        connector_output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)

        scheduler.update_connector_output(connector_output)

        scheduler._lookup_external_hit_tokens = MagicMock(side_effect=AssertionError("must not be called"))
        request = MagicMock()
        request.request_id = "r-sync"
        self.assertTrue(scheduler._degraded)
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))

    def test_update_connector_output_latches_only_once(self):
        scheduler = self._make_scheduler(hbm_on_failure=True, degraded=False)
        connector_output = MagicMock()
        connector_output.finished_recving = set()
        connector_output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)
        scheduler.update_connector_output(connector_output)
        first = scheduler._degraded

        connector_output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({2: 1}, True)
        scheduler.update_connector_output(connector_output)

        self.assertTrue(first)
        self.assertTrue(scheduler._degraded)


if __name__ == "__main__":
    unittest.main()
