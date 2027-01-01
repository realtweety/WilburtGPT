"""Compare optimization numerics using the actual checkpoint and CUDA model."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import torch

from v6.model import ModelConfig, WilburtGPT
from v6.train import TrainConfig, autocast_context, execution_model, make_optimizer


def difference(a, b):
    a, b = a.detach().float(), b.detach().float()
    return {"max_abs": (a - b).abs().max().item(),
            "relative_l2": ((a - b).norm() / a.norm().clamp_min(1e-12)).item(),
            "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all())}


def grad_difference(reference, model):
    numerator = torch.zeros((), device="cuda")
    denominator = torch.zeros((), device="cuda")
    maximum = torch.zeros((), device="cuda")
    finite = True
    for a, p in zip(reference, model.parameters()):
        b = p.grad
        if a is None or b is None:
            raise ValueError("Missing gradient")
        a, b = a.float(), b.detach().float()
        numerator += (a - b).square().sum()
        denominator += a.square().sum()
        maximum = torch.maximum(maximum, (a - b).abs().max())
        finite = finite and bool(torch.isfinite(b).all())
    return {"relative_l2": (numerator / denominator.clamp_min(1e-20)).sqrt().item(),
            "max_abs": maximum.item(), "finite": finite}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mc = ModelConfig(**state["model_config"])
    cfg = TrainConfig(**state["train_config"])
    model = WilburtGPT(mc).cuda().train()
    model.load_state_dict(state["model"])
    torch.manual_seed(123)
    x = torch.randint(mc.vocab_size, (4, 1025), device="cuda")
    results = {}

    def compute(runner, precision, x):
        model.zero_grad(set_to_none=True)
        with autocast_context(torch.device("cuda"), precision):
            logits, loss = runner(x[:, :-1], x[:, 1:])
        loss.backward()
        return logits.detach(), loss.detach()

    for precision in ("fp32", "bf16"):
        short = x[:2, :129]
        model.set_native_gqa(False)
        logits, loss = compute(model, precision, short)
        grads = [p.grad.detach().clone() for p in model.parameters()]
        model.set_native_gqa(True)
        other, other_loss = compute(model, precision, short)
        results["gqa_" + precision] = {"logits": difference(logits, other),
            "loss": difference(loss, other_loss), "gradients": grad_difference(grads, model)}
        del grads, logits, other

    model.set_native_gqa(False)
    logits, loss = compute(model, "bf16", x)
    grads = [p.grad.detach().clone() for p in model.parameters()]
    for mode in ("default", "reduce-overhead"):
        model.zero_grad(set_to_none=True)
        runner = execution_model(model, replace(cfg, compile_mode=mode))
        if mode == "reduce-overhead":
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
            torch.compiler.cudagraph_mark_step_begin()
        with autocast_context(torch.device("cuda"), "bf16"):
            other, other_loss = runner(x[:, :-1], x[:, 1:])
        other_loss.backward()
        results["compile_" + mode] = {"logits": difference(logits, other),
            "loss": difference(loss, other_loss), "gradients": grad_difference(grads, model)}
        del other, other_loss, runner
    del grads, logits

    # Compare optimizer updates from identical weights, gradients and saved moments.
    model.load_state_dict(state["model"])
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.001)
    reference = None
    for fused in (False, True):
        model.load_state_dict(state["model"])
        opt = make_optimizer(model, replace(cfg, fused_adamw=fused))
        os = deepcopy(state["optimizer"])
        for group in os["param_groups"]:
            group["fused"] = True if fused else None
            group["foreach"] = None
        opt.load_state_dict(os)
        opt.step()
        if reference is None:
            reference = [p.detach().clone() for p in model.parameters()]
        else:
            # Reuse the gradient comparator's aggregate metric for parameters.
            num = sum((a - p.detach()).square().sum() for a, p in zip(reference, model.parameters()))
            den = sum(a.square().sum() for a in reference)
            max_abs = max((a - p.detach()).abs().max().item() for a, p in zip(reference, model.parameters()))
            results["fused_optimizer"] = {"relative_parameter_l2": (num / den).sqrt().item(),
                                          "max_parameter_abs": max_abs}
        del opt, os
    for name in ("gqa_fp32", "gqa_bf16", "compile_default", "compile_reduce-overhead"):
        entry = results[name]
        if not all(entry[key]["finite"] for key in ("logits", "loss", "gradients")):
            raise AssertionError(f"Nonfinite values in {name}")
        if entry["loss"]["max_abs"] > 0.03 or entry["gradients"]["relative_l2"] > 0.05:
            raise AssertionError(f"Numerical disagreement in {name}: {entry}")
    if results["fused_optimizer"]["max_parameter_abs"] > 1e-5:
        raise AssertionError("Fused optimizer update disagrees")
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
