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
    sampling_mode: str = "random"
    native_gqa: bool = False
    fused_adamw: bool = False
    compile_mode: str = "none"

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
        if self.sampling_mode not in ("random", "shuffled"):
            raise ValueError("sampling_mode must be random or shuffled")
        if self.compile_mode not in ("none", "default", "reduce-overhead"):
            raise ValueError("Invalid compile_mode")
        if type(self.native_gqa) is not bool or type(self.fused_adamw) is not bool:
            raise ValueError("Optimization flags must be boolean")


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
        return self.batch_at(split, starts, device)

    def batch_at(self, split, starts, device):
        stream = self.streams[split]
        indices = starts.numpy()[:, None] + np.arange(self.sequence_length + 1)[None, :]
        tokens = torch.from_numpy(np.asarray(stream[indices], dtype=np.int64)).to(device)
        return tokens[:, :-1], tokens[:, 1:]


class ShuffledWindows:
    """Visit non-overlapping input windows in a seeded permutation each epoch."""

    def __init__(self, stream_length, sequence_length, seed, position=0):
        self.windows = (stream_length - 1) // sequence_length
        if self.windows < 1 or position < 0:
            raise ValueError("Invalid stream length or sampler position")
        self.sequence_length = sequence_length
        self.seed = seed
        self.position = position
        self._epoch = None
        self._order = None

    def next_starts(self, batch_size):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        parts = []
        remaining = batch_size
        while remaining:
            epoch, offset = divmod(self.position, self.windows)
            if epoch != self._epoch:
                rng = torch.Generator().manual_seed(self.seed + epoch)
                self._order = torch.randperm(self.windows, generator=rng)
                self._epoch = epoch
            take = min(remaining, self.windows - offset)
            parts.append(self._order[offset:offset + take])
            self.position += take
            remaining -= take
        return torch.cat(parts) * self.sequence_length


def make_optimizer(model, config):
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(0.9, 0.95), eps=1e-8,
        fused=True if config.fused_adamw else None,
    )


def autocast_context(device, precision):
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def execution_model(model, config):
    model.set_native_gqa(config.native_gqa)
    if config.compile_mode == "none":
        return model
    return torch.compile(model, mode=config.compile_mode)


def compatible_training_config(saved, current):
    """Allow only coordinated microbatch changes with identical update size."""
    previous = TrainConfig(**saved)
    before, after = asdict(previous), asdict(current)
    if previous.batch_size * previous.grad_accum != current.batch_size * current.grad_accum:
        return False
    if (previous.batch_size != current.batch_size or previous.grad_accum != current.grad_accum):
        if previous.sampling_mode != "shuffled":
            return False
    for key in ("batch_size", "grad_accum"):
        before.pop(key)
        after.pop(key)
    return before == after


@torch.no_grad()
def evaluate(model, streams, config, device, sequence_count=None):
    model.eval()
    generator = torch.Generator().manual_seed(config.seed + 1)
    losses = []
    remaining = sequence_count if sequence_count is not None else config.eval_batches * config.batch_size
    while remaining:
        batch_size = min(config.batch_size, remaining)
        x, y = streams.batch("validation", batch_size, generator, device)
        remaining -= batch_size
        if config.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        with autocast_context(device, config.precision):
            _, loss = model(x, y)
        losses.append(loss.float().clone() * batch_size)
    model.train()
    return (torch.stack(losses).sum() / (sequence_count if sequence_count is not None
                                        else config.eval_batches * config.batch_size)).item()


def save_checkpoint(path, model, optimizer, generator, step, model_config, config, streams, device,
                    window_position=None, eval_sequences=None, initialization=None):
    state = {
        "format_version": 1, "step": step,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "sampler_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
        "window_position": window_position, "eval_sequences": eval_sequences,
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "model_config": asdict(model_config), "train_config": asdict(config),
        "data_fingerprint": streams.fingerprint,
        "torch_version": str(torch.__version__),
        "initialization": initialization,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def run_training(model_config, config, data_dir, run_dir, resume=False, stop_after=None,
                 init_checkpoint=None, init_manifest=None):
    if bool(init_checkpoint) != bool(init_manifest) or (resume and init_checkpoint):
        raise ValueError("Initialization requires both checkpoint and manifest and cannot be combined with resume")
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
    initialization = None
    if init_checkpoint:
        state = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        original = json.loads(Path(init_manifest).read_text())
        if (state["model_config"] != asdict(model_config)
                or state["data_fingerprint"] != sha256_file(init_manifest)
                or original["tokenizer_sha256"] != streams.manifest["tokenizer_sha256"]):
            raise ValueError("Initialization model, manifest or tokenizer mismatch")
        model.load_state_dict(state["model"])
        initialization = {"checkpoint_sha256": sha256_file(init_checkpoint),
                          "manifest_sha256": sha256_file(init_manifest), "step": state["step"]}
        del state
    optimizer = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    windows = (ShuffledWindows(len(streams.streams["train"]), config.sequence_length, config.seed)
               if config.sampling_mode == "shuffled" else None)
    step = 0
    eval_sequences = config.eval_batches * config.batch_size
    if resume:
        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        if (state["format_version"] != 1 or state["model_config"] != asdict(model_config)
                or not compatible_training_config(state["train_config"], config)
                or state["data_fingerprint"] != streams.fingerprint
                or state["torch_version"] != str(torch.__version__)):
            raise ValueError("Checkpoint configuration, data or PyTorch version mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler_rng"])
        if windows is not None:
            position = state.get("window_position")
            if position != state["step"] * config.batch_size * config.grad_accum:
                raise ValueError("Checkpoint window position mismatch")
            windows.position = position
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step = state["step"]
        eval_sequences = state.get("eval_sequences") or (
            state["train_config"]["eval_batches"] * state["train_config"]["batch_size"])
        initialization = state.get("initialization")
        del state
    runner = execution_model(model, config)
    if config.compile_mode == "reduce-overhead":
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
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
        optimizer.zero_grad(set_to_none=config.compile_mode != "reduce-overhead")
        loss_sum = torch.zeros((), device=device)
        for _ in range(config.grad_accum):
            if windows is None:
                x, y = streams.batch("train", config.batch_size, generator, device)
            else:
                x, y = streams.batch_at("train", windows.next_starts(config.batch_size), device)
            if config.compile_mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            with autocast_context(device, config.precision):
                _, loss = runner(x, y)
            (loss / config.grad_accum).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        is_end = step == config.steps or step == stop_after
        if step % config.eval_interval == 0 or is_end:
            val_loss = evaluate(runner, streams, config, device, eval_sequences)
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
                            model_config, config, streams, device,
                            windows.position if windows is not None else None, eval_sequences, initialization)
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize weights only, with a fresh optimizer")
    parser.add_argument("--init-manifest", type=Path, help="Original packed data manifest for the checkpoint")
    parser.add_argument("--stop-after", type=int, help="Stop and checkpoint at this absolute step")
    args = parser.parse_args()
    try:
        config = TrainConfig(**json.loads(args.train_config.read_text(encoding="utf-8")))
        run_training(ModelConfig.from_json(args.model_config), config, args.data, args.run,
                     args.resume, args.stop_after, args.init_checkpoint, args.init_manifest)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
