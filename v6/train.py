"""Single-device, resumable pretraining for WilburtGPT v6."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .model import ModelConfig, WilburtGPT
from .tokenizer_experiment import sha256_file


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    batch_size: int = 4
    sequence_length: int = 1024
    grad_accum: int = 8
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 10
    save_interval: int = 100
    seed: int = 42
    device: str = "cuda:0"
    precision: str = "bf16"

    def __post_init__(self):
        for name in ("steps", "batch_size", "sequence_length", "grad_accum",
                     "eval_interval", "eval_batches", "save_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError("warmup_steps must be between zero and steps - 1")
        for name in ("learning_rate", "min_learning_rate", "weight_decay", "grad_clip"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate <= 0 or self.min_learning_rate > self.learning_rate or self.grad_clip <= 0:
            raise ValueError("Invalid learning rate or gradient clip")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")


def learning_rate(step, config):
    """Zero-based optimizer step, linear warmup followed by cosine decay."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_steps = config.steps - config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, decay_steps - 1)
    return config.min_learning_rate + 0.5 * (config.learning_rate - config.min_learning_rate) * (
        1 + math.cos(math.pi * min(1.0, progress))
    )


class TokenStreams:
    def __init__(self, directory, vocab_size, sequence_length):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["format_version"] != 1 or self.manifest["vocab_size"] != vocab_size:
            raise ValueError("Packed data format or vocabulary does not match model")
        self.fingerprint = sha256_file(self.directory / "manifest.json")
        self.streams = {}
        self.sequence_length = sequence_length
        for split in ("train", "validation"):
            path = self.directory / f"{split}.bin"
            if sha256_file(path) != self.manifest["splits"][split]["sha256"]:
                raise ValueError(f"{split} token file hash mismatch")
            stream = np.memmap(path, dtype=np.dtype(self.manifest["dtype"]), mode="r")
            if len(stream) != self.manifest["splits"][split]["tokens"] or len(stream) <= sequence_length:
                raise ValueError(f"{split} token stream is too short or has the wrong length")
            self.streams[split] = stream

    def batch(self, split, batch_size, generator, device):
        stream = self.streams[split]
        starts = torch.randint(len(stream) - self.sequence_length, (batch_size,), generator=generator)
        indices = starts.numpy()[:, None] + np.arange(self.sequence_length + 1)[None, :]
        tokens = torch.from_numpy(np.asarray(stream[indices], dtype=np.int64)).to(device)
        return tokens[:, :-1], tokens[:, 1:]


def make_optimizer(model, config):
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(0.9, 0.95), eps=1e-8,
    )


def autocast_context(device, precision):
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate(model, streams, config, device):
    model.eval()
    generator = torch.Generator().manual_seed(config.seed + 1)
    losses = []
    for _ in range(config.eval_batches):
        x, y = streams.batch("validation", config.batch_size, generator, device)
        with autocast_context(device, config.precision):
            _, loss = model(x, y)
        losses.append(loss.float())
    model.train()
    return torch.stack(losses).mean().item()


def save_checkpoint(path, model, optimizer, generator, step, model_config, config, streams, device):
    state = {
        "format_version": 1, "step": step,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "sampler_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "model_config": asdict(model_config), "train_config": asdict(config),
        "data_fingerprint": streams.fingerprint,
        "torch_version": str(torch.__version__),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def run_training(model_config, config, data_dir, run_dir, resume=False, stop_after=None):
    device = torch.device(config.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if config.precision == "bf16" and device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("CUDA device does not support BF16")
    if config.sequence_length > model_config.context_length:
        raise ValueError("sequence_length exceeds model context_length")
    if stop_after is not None and not 1 <= stop_after <= config.steps:
        raise ValueError("stop_after must be between 1 and steps")
    streams = TokenStreams(data_dir, model_config.vocab_size, config.sequence_length)
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError(f"Run directory is not empty: {run_dir}")
    if resume and not (run_dir / "last.pt").is_file():
        raise FileNotFoundError(f"No checkpoint in {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    model = WilburtGPT(model_config).to(device)
    optimizer = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    step = 0
    if resume:
        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        if (state["format_version"] != 1 or state["model_config"] != asdict(model_config)
                or state["train_config"] != asdict(config)
                or state["data_fingerprint"] != streams.fingerprint
                or state["torch_version"] != str(torch.__version__)):
            raise ValueError("Checkpoint configuration, data or PyTorch version mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step = state["step"]
        del state
    model.train()
    log_path = run_dir / "metrics.jsonl"
    tokens_per_step = config.batch_size * config.sequence_length * config.grad_accum
    started = time.perf_counter()
    starting_step = step
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while step < config.steps and (stop_after is None or step < stop_after):
        rate = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for _ in range(config.grad_accum):
            x, y = streams.batch("train", config.batch_size, generator, device)
            with autocast_context(device, config.precision):
                _, loss = model(x, y)
            (loss / config.grad_accum).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        is_end = step == config.steps or step == stop_after
        if step % config.eval_interval == 0 or is_end:
            val_loss = evaluate(model, streams, config, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            metrics = {
                "step": step, "tokens_seen": step * tokens_per_step,
                "train_loss": loss_sum.item() / config.grad_accum,
                "validation_loss": val_loss, "learning_rate": rate,
                "grad_norm": grad_norm.item(),
                "tokens_per_second": (step - starting_step) * tokens_per_step / elapsed,
            }
            if device.type == "cuda":
                metrics["peak_cuda_memory_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            started, starting_step = time.perf_counter(), step
        if step % config.save_interval == 0 or is_end:
            save_checkpoint(run_dir / "last.pt", model, optimizer, generator, step,
                            model_config, config, streams, device)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Stop and checkpoint at this absolute step")
    args = parser.parse_args()
    try:
        config = TrainConfig(**json.loads(args.train_config.read_text(encoding="utf-8")))
        run_training(ModelConfig.from_json(args.model_config), config, args.data, args.run,
                     args.resume, args.stop_after)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
