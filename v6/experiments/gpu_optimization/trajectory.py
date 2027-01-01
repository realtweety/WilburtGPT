"""Compare short learning trajectories from the same checkpoint and windows."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import torch

from v6.model import ModelConfig, WilburtGPT
from v6.train import (TrainConfig, TokenStreams, ShuffledWindows, autocast_context,
                      execution_model, make_optimizer, learning_rate, evaluate)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    base = TrainConfig(**state["train_config"])
    mc = ModelConfig(**state["model_config"])
    streams = TokenStreams(args.data, mc.vocab_size, base.sequence_length)
    if streams.fingerprint != state["data_fingerprint"]:
        raise ValueError("Data mismatch")
    results = {}
    for label, cfg in [
        ("baseline", base),
        ("optimized", replace(base, batch_size=8, grad_accum=1, fused_adamw=True,
                              compile_mode="default")),
    ]:
        torch.manual_seed(base.seed)
        model = WilburtGPT(mc).cuda().train()
        model.load_state_dict(state["model"])
        opt = make_optimizer(model, cfg)
        saved = deepcopy(state["optimizer"])
        for group in saved["param_groups"]:
            group["fused"] = True if cfg.fused_adamw else None
            group["foreach"] = None
        opt.load_state_dict(saved)
        del saved
        runner = execution_model(model, cfg)
        sampler = ShuffledWindows(len(streams.streams["train"]), cfg.sequence_length,
                                  cfg.seed, state["window_position"])
        losses = []
        for i in range(args.steps):
            for group in opt.param_groups:
                group["lr"] = learning_rate(state["step"] + i, cfg)
            opt.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                x, y = streams.batch_at("train", sampler.next_starts(cfg.batch_size), torch.device("cuda:0"))
                with autocast_context(torch.device("cuda:0"), cfg.precision):
                    _, loss = runner(x, y)
                (loss / cfg.grad_accum).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        torch.cuda.synchronize()
        val = evaluate(model, streams, cfg, torch.device("cuda:0"), 40)
        finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        if not finite or not torch.isfinite(torch.stack(losses)).all():
            raise AssertionError("Nonfinite training")
        results[label] = {"steps": args.steps, "validation_loss": val, "finite_parameters": finite,
                          "last_microbatch_loss": losses[-1].item(), "last_grad_norm": norm.item(),
                          "window_position": sampler.position}
        del runner, model, opt, losses, loss
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
