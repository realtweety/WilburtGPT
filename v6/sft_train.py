"""Full-parameter supervised fine-tuning with assistant-only loss."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time

import torch

from .model import ModelConfig, WilburtGPT
from .tokenizer_experiment import sha256_file
from .train import TrainConfig, autocast_context, learning_rate, make_optimizer


@dataclass(frozen=True)
class SFTConfig:
    batch_size: int = 8
    sequence_length: int = 1024
    epochs: int = 1
    learning_rate: float = 0.0001
    min_learning_rate: float = 0.00001
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_batches: int = 16
    seed: int = 42
    device: str = "cuda:0"
    precision: str = "bf16"

    def __post_init__(self):
        if min(self.batch_size, self.sequence_length, self.epochs,
               self.eval_interval, self.eval_batches) < 1:
            raise ValueError("Batch, length, epochs and intervals must be positive")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("Invalid precision")


class SFTData:
    def __init__(self, directory, sequence_length):
        self.root = Path(directory)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.fingerprint = sha256_file(self.root / "manifest.json")
        self.length = sequence_length
        if sequence_length + 1 > self.manifest["max_tokens"]:
            raise ValueError("Sequence length exceeds prepared tokens")
        self.rows = {}
        for split in ("train", "validation"):
            path = self.root / f"{split}.jsonl"
            if sha256_file(path) != self.manifest["splits"][split]["sha256"]:
                raise ValueError(f"{split} hash mismatch")
            with path.open() as stream:
                self.rows[split] = [json.loads(line) for line in stream]
            if not self.rows[split]:
                raise ValueError(f"Empty {split} split")

    def batch(self, split, indices, device):
        rows = [self.rows[split][int(i)] for i in indices]
        length = min(self.length + 1, max(len(row["ids"]) for row in rows))
        ids = torch.zeros((len(rows), length), dtype=torch.long)
        labels = torch.full((len(rows), length), -100, dtype=torch.long)
        for i, row in enumerate(rows):
            n = min(length, len(row["ids"]))
            ids[i, :n] = torch.tensor(row["ids"][:n])
            labels[i, :n] = torch.tensor(row["labels"][:n])
        ids, labels = ids.to(device), labels.to(device)
        return ids[:, :-1], labels[:, 1:]


@torch.no_grad()
def validate(model, data, cfg, device):
    model.eval()
    order = torch.randperm(len(data.rows["validation"]), generator=torch.Generator().manual_seed(cfg.seed + 1))
    total = torch.zeros((), device=device)
    count = 0
    for indices in order[:cfg.eval_batches * cfg.batch_size].split(cfg.batch_size):
        x, y = data.batch("validation", indices, device)
        n = int((y != -100).sum().item())
        with autocast_context(device, cfg.precision):
            _, loss = model(x, y)
        total += loss.float() * n
        count += n
    model.train()
    return (total / count).item()


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def train(base_path, data_path, run_path, cfg, resume=False, stop_after=None):
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    data = SFTData(data_path, cfg.sequence_length)
    run_path = Path(run_path)
    if run_path.exists() and any(run_path.iterdir()) and not resume:
        raise FileExistsError(run_path)
    run_path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    base_hash = sha256_file(base_path)
    state = torch.load(run_path / "last.pt" if resume else base_path, map_location="cpu", weights_only=True)
    mc = ModelConfig(**state["model_config"])
    if cfg.sequence_length > mc.context_length:
        raise ValueError("Sequence length exceeds model context")
    model = WilburtGPT(mc).to(device).train()
    model.load_state_dict(state["model"])
    steps_per_epoch = math.ceil(len(data.rows["train"]) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    schedule = TrainConfig(steps=total_steps, warmup_steps=cfg.warmup_steps,
                           learning_rate=cfg.learning_rate, min_learning_rate=cfg.min_learning_rate,
                           weight_decay=cfg.weight_decay, grad_clip=cfg.grad_clip,
                           fused_adamw=device.type == "cuda")
    optimizer = make_optimizer(model, schedule)
    step = 0
    best_loss = float("inf")
    if resume:
        if (state["sft_config"] != asdict(cfg) or state["data_fingerprint"] != data.fingerprint
                or state["base_sha256"] != base_hash):
            raise ValueError("SFT checkpoint configuration or data mismatch")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step = state["step"]
        best_loss = state.get("best_validation_loss", float("inf"))
    del state
    start = time.perf_counter()
    start_step = step
    while step < total_steps and (stop_after is None or step < stop_after):
        epoch, offset = divmod(step, steps_per_epoch)
        order = torch.randperm(len(data.rows["train"]), generator=torch.Generator().manual_seed(cfg.seed + epoch))
        indices = order[offset * cfg.batch_size:(offset + 1) * cfg.batch_size]
        x, y = data.batch("train", indices, device)
        lr = learning_rate(step, schedule)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, cfg.precision):
            _, loss = model(x, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        end = step == total_steps or step == stop_after
        if step % cfg.eval_interval == 0 or end:
            val = validate(model, data, cfg, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            metrics = {"step": step, "train_loss": loss.item(), "validation_loss": val,
                       "grad_norm": norm.item(), "learning_rate": lr,
                       "examples_per_second": (step - start_step) * cfg.batch_size /
                       (time.perf_counter() - start)}
            with (run_path / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            start, start_step = time.perf_counter(), step
            improved = val < best_loss
            if improved:
                best_loss = val
            checkpoint = {
                "format_version": 1, "step": step, "model": model.state_dict(),
                "model_config": asdict(mc), "optimizer": optimizer.state_dict(),
                "sft_config": asdict(cfg), "data_fingerprint": data.fingerprint,
                "tokenizer_sha256": data.manifest["tokenizer_sha256"], "base_sha256": base_hash,
                "best_validation_loss": best_loss,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            save(run_path / "last.pt", checkpoint)
            if improved:
                save(run_path / "best.pt", checkpoint)
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    cfg = SFTConfig(**json.loads(args.config.read_text()))
    train(args.base, args.data, args.run, cfg, args.resume, args.stop_after)


if __name__ == "__main__":
    main()
