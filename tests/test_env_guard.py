"""Tests for CPU-only environment enforcement and worker truth isolation."""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path

from invoice_ocr.env_guard import assert_paddle_cpu_runtime, enforce_cpu_env


class TestEnvGuard(unittest.TestCase):
    def test_enforce_cpu_env_sets_visibility_and_threads(self) -> None:
        applied = enforce_cpu_env(cpu_threads=4, enable_mkldnn=True, offline=True)
        self.assertEqual(applied["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(applied["HIP_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["PADDLE_PDX_CPU_NUM_THREADS"], "4")
        self.assertEqual(os.environ["MKL_NUM_THREADS"], "4")
        self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
        self.assertEqual(os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"], "1")
        self.assertNotIn("FLAGS_use_mkldnn", applied)
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

        applied_off = enforce_cpu_env(cpu_threads=4, enable_mkldnn=False, offline=False)
        self.assertEqual(applied_off["FLAGS_use_mkldnn"], "0")

    def test_paddle_cpu_runtime_is_cpu_only(self) -> None:
        enforce_cpu_env()
        info = assert_paddle_cpu_runtime()
        self.assertFalse(info["compiled_with_cuda"])
        self.assertTrue(info["active_device"].startswith("cpu"))


if __name__ == "__main__":
    unittest.main()
