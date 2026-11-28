#!/usr/bin/env python3
"""保存门控：过期请求不得暂停训练；核准后必须删掉请求。"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import _atomic_torch_save, _unlink_if_exists  # noqa: E402


def _load_watch():
    path = ROOT / "scripts" / "watch_train.py"
    spec = importlib.util.spec_from_file_location("watch_train", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class SaveGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.watch = _load_watch()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.main = self.dir / "ckpt_test.pt"
        self.pending, self.request, self.decision = self.watch._pending_paths(self.main)
        self.log = self.dir / "watch.log"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_request(self, it: int = 500) -> None:
        self.request.write_text(
            json.dumps(
                {
                    "iter": it,
                    "train": 8.0,
                    "val": 8.1,
                    "grad_norm": 1.2,
                    "pending": str(self.pending),
                    "main": str(self.main),
                    "best": str(self.dir / "ckpt_test_best.pt"),
                    "want_best": True,
                    "loss_fuse_eps": 1e-6,
                    "loss_fuse_high": 13.0,
                    "ckpt_rotate": 0,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def test_stale_request_without_pending_is_ignored(self) -> None:
        self._write_request(500)
        action = self.watch.handle_save_request(self.main, self.log)
        self.assertIsNone(action)
        self.assertFalse(self.request.is_file())
        self.assertFalse(self.decision.is_file())
        self.assertFalse(self.main.is_file())

    def test_approve_deletes_request_and_pending(self) -> None:
        payload = {
            "iter": 500,
            "metrics": {"train": 8.0, "val": 8.1},
            "model": {"w": 1},
        }
        _atomic_torch_save(payload, self.pending)
        self._write_request(500)
        action = self.watch.handle_save_request(self.main, self.log)
        self.assertIsNone(action)
        self.assertTrue(self.main.is_file())
        self.assertFalse(self.pending.is_file())
        self.assertFalse(self.request.is_file())
        decision = json.loads(self.decision.read_text(encoding="utf-8"))
        self.assertEqual(decision["decision"], "approve")
        self.assertEqual(decision["iter"], 500)

    def test_unlink_request_before_rewrite(self) -> None:
        self._write_request(500)
        self.decision.write_text("{}", encoding="utf-8")
        _unlink_if_exists(self.request)
        _unlink_if_exists(self.decision)
        self.assertFalse(self.request.is_file())
        self.assertFalse(self.decision.is_file())
        self.assertIsNone(self.watch.handle_save_request(self.main, self.log))


if __name__ == "__main__":
    unittest.main()
