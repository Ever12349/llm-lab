#!/usr/bin/env python3
"""mid300 档位默认值、参数量，以及 --reset-best 对继承 best_val 的处理。"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    MODEL_TIERS,
    TrainConfig,
    apply_model_tier,
    apply_tier_data_paths,
    count_gpt_params,
)
from train import initial_best_val, parse_args  # noqa: E402


class Mid300TierTest(unittest.TestCase):
    def test_shape_and_optim_defaults(self):
        cfg = TrainConfig()
        apply_model_tier(cfg, "mid300")
        self.assertEqual(cfg.n_layer, 20)
        self.assertEqual(cfg.n_head, 16)
        self.assertEqual(cfg.n_embd, 1024)
        self.assertEqual(cfg.block_size, 512)
        self.assertEqual(cfg.batch_size, 1)
        self.assertEqual(cfg.checkpoint_name, "ckpt_mid300_spm50k.pt")
        self.assertAlmostEqual(cfg.learning_rate, 7e-5)
        self.assertAlmostEqual(cfg.min_lr, 1e-5)
        self.assertEqual(cfg.warmup_iters, 4000)
        self.assertEqual(cfg.grad_accum, 16)
        self.assertEqual(cfg.dropout, 0.0)
        self.assertTrue(cfg.decay_only_2d)
        self.assertAlmostEqual(cfg.adam_eps, 1e-6)
        self.assertEqual(cfg.batch_size * cfg.grad_accum * cfg.block_size, 8192)

    def test_param_count_tied_50k(self):
        n = count_gpt_params(
            vocab_size=50000,
            block_size=512,
            n_layer=20,
            n_embd=1024,
            bias=True,
            tied=True,
        )
        self.assertEqual(n, 303_650_816)
        self.assertEqual(MODEL_TIERS["mid300"]["n_layer"], 20)

    def test_mid120_unchanged(self):
        cfg = TrainConfig()
        apply_model_tier(cfg, "mid120")
        self.assertEqual(cfg.n_layer, 12)
        self.assertEqual(cfg.n_head, 12)
        self.assertEqual(cfg.n_embd, 768)
        self.assertEqual(cfg.checkpoint_name, "ckpt_mid120_spm50k.pt")
        self.assertEqual(cfg.grad_accum, 1)
        self.assertAlmostEqual(cfg.learning_rate, 1e-4)
        self.assertEqual(cfg.warmup_iters, 2000)

    def test_data_paths_only_when_requested(self):
        cfg = TrainConfig()
        cfg.tokenizer_backend = "spm"
        apply_model_tier(cfg, "mid300")
        # 未请求覆盖时，保持 TrainConfig / 后端默认，避免误改 mid120 路径逻辑
        self.assertEqual(cfg.train_bin, "data/train.bin")
        apply_tier_data_paths(
            cfg,
            "mid300",
            override_train_bin=True,
            override_val_bin=True,
            override_spm_model=True,
            override_tokens_meta=True,
        )
        self.assertEqual(cfg.train_bin, "data/spm_v2_50k_unigram_train.bin")
        self.assertEqual(cfg.val_bin, "data/spm_v2_50k_unigram_val.bin")
        self.assertEqual(
            cfg.spm_model_path,
            "data/spm_vocabs_v2/spm_v2_50k_unigram.model",
        )
        self.assertEqual(cfg.tokens_meta, "data/tokens_meta_spm_v2_50k_unigram.json")


class ResetBestTest(unittest.TestCase):
    def test_inherits_best_val(self):
        ckpt = {"best_val": 3.7968, "metrics": {"val": 4.01}}
        self.assertAlmostEqual(initial_best_val(ckpt), 3.7968)

    def test_reset_ignores_inherited(self):
        ckpt = {"best_val": 3.7968, "metrics": {"val": 4.01}}
        self.assertTrue(math.isinf(initial_best_val(ckpt, reset_best=True)))

    def test_falls_back_to_metrics_val(self):
        ckpt = {"metrics": {"val": 3.9}}
        self.assertAlmostEqual(initial_best_val(ckpt), 3.9)

    def test_no_ckpt_is_inf(self):
        self.assertTrue(math.isinf(initial_best_val(None)))

    def test_cli_default_off(self):
        with patch.object(sys, "argv", ["train.py"]):
            args = parse_args()
        self.assertFalse(args.reset_best)
        self.assertIsNone(args.grad_accum)


if __name__ == "__main__":
    unittest.main()
