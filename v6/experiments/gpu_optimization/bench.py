"""Isolated training benchmark. Run from the optimization worktree."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics
import time

import torch

from v6.model import ModelConfig, WilburtGPT
from v6.train import (TrainConfig, TokenStreams, ShuffledWindows, autocast_context,
                      execution_model, make_optimizer, learning_rate)


def synchronize():
    torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--gqa", action="store_true")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.batch not in (2, 4, 8) or min(args.warmup, args.steps, args.repeats) < 1:
        p.error("Invalid batch or iteration count")
    if args.output.exists():
        p.error("Output exists")
    init_start = time.perf_counter()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mc = ModelConfig(**state["model_config"])
    original = TrainConfig(**state["train_config"])
    cfg = replace(original, batch_size=args.batch, grad_accum=8 // args.batch,
                  native_gqa=args.gqa, fused_adamw=args.fused, compile_mode=args.compile)
    streams = TokenStreams(args.data, mc.vocab_size, cfg.sequence_length)
    if streams.fingerprint != state["data_fingerprint"]:
        raise ValueError("Checkpoint/data mismatch")
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = WilburtGPT(mc).to(device).train()
    opt = make_optimizer(model, cfg)
    runner = execution_model(model, cfg)
    if cfg.compile_mode == "reduce-overhead":
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
    position = state["window_position"]
    if position is None:
        raise ValueError("Expected shuffled-window checkpoint")

    def reset():
        model.load_state_dict(state["model"])
        optim_state = deepcopy(state["optimizer"])
        for group in optim_state["param_groups"]:
            group["fused"] = True if cfg.fused_adamw else None
            group["foreach"] = None
        opt.load_state_dict(optim_state)
        torch.manual_seed(cfg.seed)
        return ShuffledWindows(len(streams.streams["train"]), cfg.sequence_length, cfg.seed, position)

    def step(sampler, index):
        for group in opt.param_groups:
            group["lr"] = learning_rate(min(state["step"] + index, cfg.steps - 1), cfg)
        opt.zero_grad(set_to_none=cfg.compile_mode != "reduce-overhead")
        for _ in range(cfg.grad_accum):
            x, y = streams.batch_at("train", sampler.next_starts(cfg.batch_size), device)
            if cfg.compile_mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            with autocast_context(device, cfg.precision):
                _, loss = runner(x, y)
            (loss / cfg.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        opt.step()
        return loss.detach()

    sampler = reset()
    synchronize()
    init_seconds = time.perf_counter() - init_start
    first_start = time.perf_counter()
    loss = step(sampler, 0)
    synchronize()
    first_seconds = time.perf_counter() - first_start
    for i in range(1, args.warmup):
        loss = step(sampler, i)
    synchronize()
    measurements = []
    for repeat in range(args.repeats):
        sampler = reset()
        synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for i in range(args.steps):
            loss = step(sampler, i)
        synchronize()
        elapsed = time.perf_counter() - start
        rate = args.steps * cfg.batch_size * cfg.grad_accum * cfg.sequence_length / elapsed
        measurements.append({"seconds": elapsed, "tokens_per_second": rate,
                             "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                             "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                             "last_loss": loss.item()})
        print(f"repeat {repeat + 1}: {rate:,.0f} tokens/s", flush=True)

    backends = []
    if args.profile:
        sampler = reset()
        synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            step(sampler, 0)
            synchronize()
        backends = sorted({event.key for event in prof.key_averages()
                           if "scaled_dot_product" in event.key or "flash_attention" in event.key
                           or "efficient_attention" in event.key or "cudnn_attention" in event.key})

    rates = [x["tokens_per_second"] for x in measurements]
    report = {"config": asdict(cfg), "device": torch.cuda.get_device_name(device),
              "torch": str(torch.__version__), "checkpoint_step": state["step"],
              "start_window_position": position, "init_seconds": init_seconds,
              "first_step_seconds_including_compile": first_seconds, "warmup_steps": args.warmup,
              "timed_steps_per_repeat": args.steps, "measurements": measurements,
              "mean_tokens_per_second": statistics.mean(rates),
              "stdev_tokens_per_second": statistics.stdev(rates) if len(rates) > 1 else 0,
              "sdpa_events": backends,
              "timing_scope": "training windows, transfer, forward, backward, clipping and optimizer; excludes evaluation and checkpoint I/O"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
