"""Time AdamW updates with identical checkpoint moments and gradients."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time
import torch

from v6.model import ModelConfig, WilburtGPT
from v6.train import TrainConfig, make_optimizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**state["train_config"])
    model = WilburtGPT(ModelConfig(**state["model_config"])).cuda()
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.001)
    results = {}
    for fused in (False, True):
        rates = []
        for _ in range(3):
            model.load_state_dict(state["model"])
            opt = make_optimizer(model, replace(cfg, fused_adamw=fused))
            saved = deepcopy(state["optimizer"])
            for group in saved["param_groups"]:
                group["fused"] = True if fused else None
                group["foreach"] = None
            opt.load_state_dict(saved)
            for i in range(5):
                opt.step()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i in range(100):
                opt.step()
            torch.cuda.synchronize()
            rates.append((time.perf_counter() - start) * 1000 / 100)
            del opt, saved
        results["fused" if fused else "ordinary"] = {
            "wall_ms_per_step": rates, "mean_ms": statistics.mean(rates)}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
