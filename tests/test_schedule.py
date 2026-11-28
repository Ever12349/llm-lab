"""学习率日程：拉长余弦终点、续训时不要沿用过短的旧 schedule_end。"""
from __future__ import annotations

import math
import unittest

from config import get_lr, resolve_schedule_end

PEAK = 1e-4
FLOOR = 1e-5
WARMUP = 2000
EPOCH_END = 160071


def _lr(it: int, end: int) -> float:
    return get_lr(
        it,
        max_iters=end,
        learning_rate=PEAK,
        warmup_iters=WARMUP,
        min_lr=FLOOR,
    )


class ResolveScheduleEndTest(unittest.TestCase):
    def test_default_is_run_end(self):
        self.assertEqual(
            resolve_schedule_end(start_iter=50000, max_iters=50000),
            100000,
        )

    def test_cli_overrides_saved(self):
        self.assertEqual(
            resolve_schedule_end(
                start_iter=50000,
                max_iters=50000,
                cli_schedule_end=EPOCH_END,
                saved_schedule_end=50000,
            ),
            EPOCH_END,
        )

    def test_cli_shorter_than_run_end_raises(self):
        with self.assertRaises(ValueError):
            resolve_schedule_end(
                start_iter=50000,
                max_iters=50000,
                cli_schedule_end=80000,
            )

    def test_saved_used_if_not_shorter_than_run_end(self):
        self.assertEqual(
            resolve_schedule_end(
                start_iter=100000,
                max_iters=60071,
                saved_schedule_end=EPOCH_END,
            ),
            EPOCH_END,
        )

    def test_short_saved_schedule_is_ignored(self):
        # 50k 主权重里的 schedule_end=50000，续训到 10 万时不能沿用，否则会一直停在 min_lr
        self.assertEqual(
            resolve_schedule_end(
                start_iter=50000,
                max_iters=50000,
                saved_schedule_end=50000,
            ),
            100000,
        )


class StretchedCosineTest(unittest.TestCase):
    def test_warmup_peak_and_floor(self):
        self.assertAlmostEqual(_lr(WARMUP, EPOCH_END), PEAK, places=12)
        self.assertAlmostEqual(_lr(EPOCH_END, EPOCH_END), FLOOR, places=12)

    def test_resume_from_50k_is_between_floor_and_peak(self):
        lr = _lr(50001, EPOCH_END)
        self.assertGreater(lr, FLOOR)
        self.assertLess(lr, PEAK)
        # 按一个 epoch 重拉余弦后，50k 处大约在 8.09e-5，而不是旧日程的 1e-5
        self.assertAlmostEqual(lr, 8.090e-5, delta=2e-7)

    def test_at_100k_still_above_floor(self):
        lr = _lr(100000, EPOCH_END)
        self.assertGreater(lr, FLOOR)
        self.assertAlmostEqual(lr, 3.844e-5, delta=2e-7)


if __name__ == "__main__":
    unittest.main()
