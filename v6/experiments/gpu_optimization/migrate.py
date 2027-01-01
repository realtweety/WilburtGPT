"""Copy a checkpoint to a new run with explicitly approved runtime optimizations."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
import torch

from v6.train import TrainConfig, compatible_training_config
from v6.tokenizer_experiment import sha256_file


def migrate(source, destination, target_config):
    source, destination = Path(source), Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(source, map_location="cpu", weights_only=True)
    previous = TrainConfig(**state["train_config"])
    # Runtime flags can change only through this explicit migration.
    comparable = replace(target_config, native_gqa=previous.native_gqa,
                         fused_adamw=previous.fused_adamw, compile_mode=previous.compile_mode)
    if not compatible_training_config(state["train_config"], comparable):
        raise ValueError("Unrelated training settings or effective batch changed")
    if state["window_position"] != state["step"] * previous.batch_size * previous.grad_accum:
        raise ValueError("Unexpected sampler position")
    state["eval_sequences"] = state.get("eval_sequences") or previous.eval_batches * previous.batch_size
    state["train_config"] = asdict(target_config)
    for group in state["optimizer"]["param_groups"]:
        group["fused"] = True if target_config.fused_adamw else None
        group["foreach"] = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".migration-") as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        torch.save(state, staged / "last.pt")
        (staged / "migration.json").write_text(json.dumps({
            "source_sha256": sha256_file(source), "step": state["step"],
            "previous_config": asdict(previous), "target_config": asdict(target_config),
        }, indent=2) + "\n")
        os.rename(staged, destination)
    return state["step"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = TrainConfig(**json.loads(args.config.read_text()))
    print("Migrated step", migrate(args.source, args.destination, config))


if __name__ == "__main__":
    main()
