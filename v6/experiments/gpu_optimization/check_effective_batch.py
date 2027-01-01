"""Check a full effective update against the proposed compiled microbatch."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch

from v6.model import ModelConfig, WilburtGPT
from v6.train import (TrainConfig, TokenStreams, ShuffledWindows, autocast_context,
                      execution_model)
from .check_numerics import grad_difference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**state["train_config"])
    mc = ModelConfig(**state["model_config"])
    streams = TokenStreams(args.data, mc.vocab_size, cfg.sequence_length)
    if streams.fingerprint != state["data_fingerprint"]:
        raise ValueError("Data mismatch")
    sampler = ShuffledWindows(len(streams.streams["train"]), cfg.sequence_length,
                              cfg.seed, state["window_position"])
    starts = sampler.next_starts(8)
    model = WilburtGPT(mc).cuda().train()
    model.load_state_dict(state["model"])
    device = torch.device("cuda:0")
    model.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for part in starts.split(2):
        x, y = streams.batch_at("train", part, device)
        with autocast_context(device, "bf16"):
            logits, loss = model(x, y)
        (loss / 4).backward()
        total += loss.detach() / 4
    grads = [p.grad.detach().clone() for p in model.parameters()]
    del logits, loss
    model.zero_grad(set_to_none=True)
    runner = execution_model(model, replace(cfg, compile_mode="default"))
    x, y = streams.batch_at("train", starts, device)
    with autocast_context(device, "bf16"):
        logits, loss = runner(x, y)
    loss.backward()
    result = {"baseline_loss": total.item(), "compiled_loss": loss.item(),
              "loss_abs_difference": abs(total.item() - loss.item()),
              "gradients": grad_difference(grads, model)}
    if not result["gradients"]["finite"] or result["loss_abs_difference"] > 0.03:
        raise AssertionError(result)
    if result["gradients"]["relative_l2"] > 0.05:
        raise AssertionError(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
