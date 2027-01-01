"""Compare checkpoints on the same fixed validation windows."""
import argparse
import json
import math
from pathlib import Path

import torch

from .model import ModelConfig, WilburtGPT
from .train import TrainConfig, TokenStreams, evaluate
from .tokenizer_experiment import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH, repeatable")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.batches, args.batch_size) < 1 or args.output.exists():
        parser.error("Batch counts must be positive and output must be new")
    device = torch.device(args.device)
    cfg = TrainConfig(batch_size=args.batch_size, sequence_length=1024, eval_batches=args.batches,
                      seed=args.seed, device=str(device), precision="bf16" if device.type == "cuda" else "fp32")
    manifest = json.loads((args.data / "manifest.json").read_text())
    streams = TokenStreams(args.data, manifest["vocab_size"], cfg.sequence_length)
    results = {}
    for item in args.checkpoint:
        if "=" not in item:
            parser.error("Checkpoint must be NAME=PATH")
        name, path = item.split("=", 1)
        if not name or name in results:
            parser.error("Checkpoint names must be nonempty and unique")
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = ModelConfig(**state["model_config"])
        if config.vocab_size != manifest["vocab_size"] or config.context_length < cfg.sequence_length:
            parser.error("Model dimensions do not match validation data")
        model = WilburtGPT(config).to(device)
        model.load_state_dict(state["model"])
        step = state["step"]
        del state
        loss = evaluate(model, streams, cfg, device)
        results[name] = {"step": step, "checkpoint_sha256": sha256_file(path),
                         "validation_loss": loss, "perplexity": math.exp(loss)}
        del model
    report = {"seed": args.seed, "sampled_tokens": args.batches * args.batch_size * cfg.sequence_length,
              "data_fingerprint": streams.fingerprint, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
