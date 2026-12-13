"""Regression checks for the plain Base depth comparison."""
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from palimpsa.model import Config, PalimpsaLM, count_params, ladder_config
from palimpsa.train import build_args, lr_at
from scripts.gqa7_pair import TARGET_TOKENS, equal_time_branch_args, train_args


def test_gqa7_uses_existing_base_config_and_checkpoint_schema():
    base = ladder_config("10M", "base")
    deep = ladder_config("gqa-7", "base")
    assert deep == Config(**{**asdict(base), "n_layers": 7, "d_ff": 832})
    with torch.device("meta"):
        assert count_params(PalimpsaLM(base)) == (21_730_944, 9_442_944)
        assert count_params(PalimpsaLM(Config(**asdict(deep)))) == (21_756_416, 9_468_416)
    with pytest.raises(ValueError, match="plain pre-norm Base"):
        ladder_config("gqa-7", "base", attn_gate="headwise")


def test_gqa7_workers_share_training_arguments_and_schedule(tmp_path):
    args = [build_args(train_args(arm, "train", Path("tokens"), tmp_path / arm, 16, "cuda"))
            for arm in ("base", "gqa7")]
    assert args[1].steps * args[1].global_batch_tokens == TARGET_TOKENS == 435_027_968
    for config in args:
        assert config.variant == "base"
        assert config.global_batch_tokens // (config.micro_batch * config.seq_len) == 2
        assert (config.warmup, config.decay_start) == (200, 11_284)
        assert lr_at(199, config) == pytest.approx(0.003)
        assert lr_at(config.steps, config) == 0
    assert vars(args[0]) | {"stage": args[1].stage, "out": args[1].out} == vars(args[1])
    for config in args:
        assert config.keep_steps == "512,2048,10496,11284,12350"


def test_equal_time_branch_resumes_gqa7_optimizer_at_matched_stable_step(tmp_path):
    command = equal_time_branch_args("tokens", "gqa7/stable_step10496.pt", "gqa7_equal_time")
    args = build_args(command)
    assert args.stage == "gqa-7" and args.variant == "base"
    assert args.resume == "gqa7/stable_step10496.pt"
    assert args.steps == 12_350 and args.decay_start == 10_496
    assert args.lr == 0.003 and args.warmup == 200
