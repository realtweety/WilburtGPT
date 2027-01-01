"""Measure first and repeat compiled validation calls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import torch
from v6.model import ModelConfig, WilburtGPT
from v6.train import TrainConfig, TokenStreams, execution_model, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = replace(TrainConfig(**state["train_config"]), batch_size=8, grad_accum=1,
                  fused_adamw=True, compile_mode="default")
    mc = ModelConfig(**state["model_config"])
    streams = TokenStreams(args.data, mc.vocab_size, cfg.sequence_length)
    model = WilburtGPT(mc).cuda()
    model.load_state_dict(state["model"])
    runner = execution_model(model, cfg)
    results = []
    for _ in range(2):
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = evaluate(runner, streams, cfg, torch.device("cuda:0"), sequence_count=40)
        torch.cuda.synchronize()
        results.append({"seconds": time.perf_counter() - start, "loss": loss})
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
