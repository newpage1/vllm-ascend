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
"""Unit tests for KV transfer failure handling in ascend_store.

This module tests the record_failed_blocks function which handles KV transfer
failures by recording which blocks failed to load during the transfer process.
"""

import queue
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

if not hasattr(torch, "npu"):
    torch.npu = types.SimpleNamespace(Event=type("Event", (), {}))  # type: ignore[attr-defined]

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreBatch,
    KVCacheStoreSendingThread,
    QuiescedStoreError,
    UnknownStoreOwnership,
    record_failed_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


class TestRecordFailedBlocks(unittest.TestCase):
    """Test cases for the record_failed_blocks function.

    The record_failed_blocks function takes a list of block IDs and their corresponding
    return codes from a KV transfer operation, and returns a set of block IDs that failed
    (i.e., those with non-zero return codes).
    """

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_all_blocks_succeed(self, mock_logger: MagicMock):
        """Test when all blocks are transferred successfully (all return codes are 0)."""
        block_ids: list[int] = [1, 2, 3, 4, 5]
        ret_codes: list[int] = [0, 0, 0, 0, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, set())
        self.assertEqual(len(result), 0)
        mock_logger.error.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_all_blocks_fail(self, mock_logger: MagicMock):
        """Test when all blocks fail to transfer (all return codes are non-zero)."""
        block_ids: list[int] = [1, 2, 3, 4, 5]
        ret_codes: list[int] = [1, 2, 3, 4, 5]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {1, 2, 3, 4, 5})
        self.assertEqual(len(result), 5)
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_partial_blocks_fail(self, mock_logger: MagicMock):
        """Test when some blocks fail and some succeed."""
        block_ids: list[int] = [1, 2, 3, 4, 5]
        ret_codes: list[int] = [0, 1, 0, 2, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {2, 4})
        self.assertEqual(len(result), 2)
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_empty_lists(self, mock_logger: MagicMock):
        """Test with empty block_ids and ret_codes."""
        block_ids: list[int] = []
        ret_codes: list[int] = []

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, set())
        mock_logger.error.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_single_block_succeed(self, mock_logger: MagicMock):
        """Test with a single block that succeeds."""
        block_ids: list[int] = [42]
        ret_codes: list[int] = [0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, set())
        mock_logger.error.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_single_block_fail(self, mock_logger: MagicMock):
        """Test with a single block that fails."""
        block_ids: list[int] = [42]
        ret_codes: list[int] = [1]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {42})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_negative_return_codes(self, mock_logger: MagicMock):
        """Test with negative return codes (error conditions)."""
        block_ids: list[int] = [1, 2, 3]
        ret_codes: list[int] = [0, -1, -2]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {2, 3})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_large_block_ids(self, mock_logger: MagicMock):
        """Test with large block ID values."""
        block_ids: list[int] = [1000000, 2000000, 3000000]
        ret_codes: list[int] = [0, 1, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {2000000})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_mixed_error_codes(self, mock_logger: MagicMock):
        """Test with various non-zero error codes."""
        block_ids: list[int] = [10, 20, 30, 40, 50]
        ret_codes: list[int] = [0, -1, 100, 0, 999]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {20, 30, 50})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_logs_failed_blocks(self, mock_logger: MagicMock):
        """Test that failed blocks are logged."""
        block_ids: list[int] = [1, 2, 3]
        ret_codes: list[int] = [0, 1, 2]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {2, 3})
        mock_logger.error.assert_called_once()
        call_args = mock_logger.error.call_args[0]
        log_msg = call_args[0]
        self.assertIn("Failed to load blocks", log_msg)
        # The last argument is the failed blocks set
        self.assertEqual(call_args[-1], {2, 3})

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_no_log_when_all_succeed(self, mock_logger: MagicMock):
        """Test that no error is logged when all blocks succeed."""
        block_ids: list[int] = [1, 2, 3]
        ret_codes: list[int] = [0, 0, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, set())
        mock_logger.error.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_non_hybrid_single_block_semantics(self, mock_logger: MagicMock):
        """Test non-hybrid callers still map one return code to one block."""
        block_ids: list[int] = [10, 11, 12]
        ret_codes: list[int] = [0, 1, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {11})
        mock_logger.error.assert_called_once()


class TestRecordFailedBlocksEdgeCases(unittest.TestCase):
    """Additional edge case tests for record_failed_blocks."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_duplicate_block_ids_all_fail(self, mock_logger: MagicMock):
        """Test with duplicate block IDs that all fail."""
        # Note: This tests the behavior with duplicates
        # The set will deduplicate, but all should be marked as failed
        block_ids: list[int] = [1, 1, 2, 2]
        ret_codes: list[int] = [1, 1, 2, 2]

        result = record_failed_blocks(block_ids, ret_codes)

        # Set deduplicates, so we get unique failed block IDs
        self.assertEqual(result, {1, 2})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_zero_block_id_with_failure(self, mock_logger: MagicMock):
        """Test with block ID 0 failing."""
        block_ids: list[int] = [0, 1, 2]
        ret_codes: list[int] = [1, 0, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {0})
        mock_logger.error.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_consecutive_failures(self, mock_logger: MagicMock):
        """Test with consecutive block failures."""
        block_ids: list[int] = [100, 101, 102, 103, 104]
        ret_codes: list[int] = [1, 1, 1, 0, 0]

        result = record_failed_blocks(block_ids, ret_codes)

        self.assertEqual(result, {100, 101, 102})
        mock_logger.error.assert_called_once()


class TestAscendStoreConnector(unittest.TestCase):
    """Regression tests for connector-level load failure reporting."""

    def test_get_block_ids_with_load_errors_forwards_to_worker(self):
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.connector_worker = MagicMock()
        connector.connector_worker.get_block_ids_with_load_errors.return_value = {3, 7}

        result = connector.get_block_ids_with_load_errors()

        self.assertEqual(result, {3, 7})
        connector.connector_worker.get_block_ids_with_load_errors.assert_called_once_with()


class TestKVCacheStoreSendingThreadDegradation(unittest.TestCase):
    """HBM-only degradation of the AscendStore sending thread.

    Under ``store_failure_policy=hbm_only`` a QuiescedStoreError proves every
    source read settled, so the thread degrades (save_disabled) instead of
    killing EngineCore through raise_if_failed. An UnknownStoreOwnership keeps
    the fatal semantics because the backend terminal state is unknown.
    """

    def _make_thread(self, hbm_on_failure: bool) -> KVCacheStoreSendingThread:
        thread = object.__new__(KVCacheStoreSendingThread)
        threading.Thread.__init__(thread, name="test-sending-thread")
        thread.m_store = MagicMock()
        thread.ready_event = threading.Event()
        thread.request_queue = queue.Queue()
        thread._stopping = threading.Event()
        thread._request_submit_lock = threading.Lock()
        thread._fatal_error = None
        thread.hbm_on_failure = hbm_on_failure
        thread.save_disabled = threading.Event()
        thread.done_task_lock = threading.Lock()
        thread.finished_requests = set()
        thread.stored_requests = {}
        thread._next_local_store_job_id = -1
        thread.completed_events_lock = threading.Lock()
        thread.completed_events = {}
        thread.enable_kv_event = False
        thread._saved_offsets = {}
        thread._retry_token_ids = {}
        thread.tp_rank = 0
        thread.worker = None
        return thread

    def test_quiesced_store_error_does_not_raise_if_failed(self):
        thread = self._make_thread(hbm_on_failure=True)
        thread._fatal_error = QuiescedStoreError("put failed keys")

        thread.raise_if_failed()

    def test_no_fatal_error_does_not_raise_if_failed(self):
        thread = self._make_thread(hbm_on_failure=True)

        thread.raise_if_failed()

    def test_unknown_store_ownership_still_raises(self):
        thread = self._make_thread(hbm_on_failure=True)
        thread._fatal_error = UnknownStoreOwnership("put raised")

        with self.assertRaises(RuntimeError):
            thread.raise_if_failed()

    def test_preserve_mode_still_raises_on_quiesced(self):
        thread = self._make_thread(hbm_on_failure=False)
        thread._fatal_error = QuiescedStoreError("put failed keys")

        with self.assertRaises(RuntimeError):
            thread.raise_if_failed()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_run_quiesced_drains_queue_and_completes_batch_fence(self, mock_logger: MagicMock):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r1", event_id=7)
        thread.add_stored_request(request)
        batch = KVCacheStoreBatch()
        thread.request_queue.put(request)
        thread.request_queue.put(batch)
        thread.request_queue.put(None)
        error = QuiescedStoreError("put failed keys")
        thread._handle_request = MagicMock(side_effect=error)

        thread.run()

        self.assertTrue(batch.done.is_set())
        self.assertEqual(thread.finished_requests, {"r1"})
        self.assertEqual(thread.stored_requests, {})
        self.assertEqual(thread.completed_events, {7: 1})
        self.assertEqual(thread.request_queue.unfinished_tasks, 0)
        self.assertIs(thread._fatal_error, error)
        thread.raise_if_failed()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_run_unknown_ownership_leaves_queue_undrained(self, mock_logger: MagicMock):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r1", event_id=7)
        thread.add_stored_request(request)
        batch = KVCacheStoreBatch()
        thread.request_queue.put(request)
        thread.request_queue.put(batch)
        thread._handle_request = MagicMock(side_effect=UnknownStoreOwnership("put raised"))

        thread.run()

        # Fail-closed: the store job stays registered so released-block
        # fences never publish a reuse, and the engine keeps the fatal error.
        self.assertFalse(batch.done.is_set())
        self.assertEqual(thread.stored_requests, {"r1": {request.store_job_id}})
        self.assertNotEqual(thread.request_queue.unfinished_tasks, 0)
        with self.assertRaises(RuntimeError):
            thread.raise_if_failed()

    def test_add_save_batch_rejects_after_save_disabled(self):
        thread = self._make_thread(hbm_on_failure=True)
        thread.save_disabled.set()
        request = ReqMeta(req_id="r2", event_id=5)

        save_batch = thread.add_save_batch([request])

        self.assertTrue(save_batch.done.is_set())
        self.assertEqual(thread.request_queue.qsize(), 0)
        self.assertEqual(thread.stored_requests, {})
        self.assertEqual(thread.completed_events, {5: 1})

    def test_add_save_batch_accepts_when_healthy(self):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r3")

        save_batch = thread.add_save_batch([request])

        self.assertFalse(save_batch.done.is_set())
        self.assertEqual(thread.request_queue.qsize(), 2)
        self.assertEqual(thread.stored_requests, {"r3": {request.store_job_id}})
        self.assertEqual(thread.completed_events, {})

    def test_handle_request_skips_store_after_save_disabled(self):
        thread = self._make_thread(hbm_on_failure=True)
        thread.save_disabled.set()
        request = ReqMeta(req_id="r4")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock()

        thread.request_queue.put(request)
        thread._handle_request(request)

        thread._handle_stored_request.assert_not_called()
        # The job is still released: the scheduler pin must not leak when the
        # save path is degraded.
        self.assertEqual(thread.stored_requests, {})
        self.assertEqual(thread.request_queue.unfinished_tasks, 0)

    def test_handle_request_soft_failure_disables_save(self):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r5")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock(return_value=False)

        thread.request_queue.put(request)
        thread._handle_request(request)

        self.assertTrue(thread.save_disabled.is_set())
        self.assertEqual(thread.stored_requests, {})
        self.assertEqual(thread.finished_requests, {"r5"})

    def test_handle_request_quiesced_error_propagates_after_disabling_save(self):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r6")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock(
            side_effect=QuiescedStoreError("KV store PUT returned failed keys for r6")
        )

        with self.assertRaises(QuiescedStoreError):
            thread.request_queue.put(request)
            thread._handle_request(request)

        self.assertTrue(thread.save_disabled.is_set())
        # A settled backend failure must still release the tracked job.
        self.assertEqual(thread.stored_requests, {})
        self.assertEqual(thread.finished_requests, {"r6"})

    def test_handle_request_unknown_ownership_keeps_job_registered(self):
        thread = self._make_thread(hbm_on_failure=True)
        request = ReqMeta(req_id="r7")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock(side_effect=UnknownStoreOwnership("put raised"))

        with self.assertRaises(UnknownStoreOwnership):
            thread.request_queue.put(request)
            thread._handle_request(request)

        # The job stays registered: the released-block fence must keep
        # waiting so the possibly-live DMA never reads a reused block.
        self.assertEqual(thread.stored_requests, {"r7": {request.store_job_id}})


if __name__ == "__main__":
    unittest.main()
