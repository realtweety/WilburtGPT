"""Evaluate a saved base model on validation windows and prompt continuations."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import ModelConfig, WilburtGPT
from .tokenizer_experiment import sha256_file
from .train import TrainConfig, TokenStreams, autocast_context, evaluate

PROMPTS = [
    "The library in the small town",
    "A rainbow appears when",
    "The best way to prepare a cup of tea is",
    "In the story, the young traveler",
    "The difference between a river and a lake is",
    "When I opened the door,",
]


@torch.inference_mode()
def generate(model, tokenizer, prompt, device, precision, max_new_tokens, temperature, top_k, rng):
    ids = [tokenizer.token_to_id("<|bos|>"), *tokenizer.encode(prompt, add_special_tokens=False).ids]
    sequence = torch.tensor([ids], dtype=torch.long, device=device)
    generated = []
    eos = tokenizer.token_to_id("<|eos|>")
    for _ in range(max_new_tokens):
        with autocast_context(device, precision):
            logits, _ = model(sequence[:, -model.config.context_length:])
        scores = logits[0, -1].float() / temperature
        values, indices = torch.topk(scores, min(top_k, scores.numel()))
        next_id = indices[torch.multinomial(values.softmax(dim=-1), 1, generator=rng)]
        value = next_id.item()
        if value == eos:
            break
        generated.append(value)
        sequence = torch.cat((sequence, next_id.view(1, 1)), dim=1)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validation-batches", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if min(args.validation_batches, args.max_new_tokens, args.top_k) <= 0 or args.temperature <= 0:
        parser.error("Batch count, token count, top-k and temperature must be positive")
    if args.output.exists():
        parser.error("Output already exists")
    device = torch.device(args.device)
    precision = "bf16" if device.type == "cuda" else "fp32"
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**state["model_config"])
    training_config = TrainConfig(**state["train_config"])
    streams = TokenStreams(args.data, config.vocab_size, training_config.sequence_length)
    if streams.fingerprint != state["data_fingerprint"]:
        parser.error("Dataset does not match the checkpoint")
    if sha256_file(args.tokenizer) != streams.manifest["tokenizer_sha256"]:
        parser.error("Tokenizer does not match the packed dataset")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = WilburtGPT(config).to(device)
    model.load_state_dict(state["model"])
    step = state["step"]
    del state
    model.eval()
    validation_config = replace(training_config, eval_batches=args.validation_batches, seed=args.seed,
                                precision=precision, device=str(device))
    loss = evaluate(model, streams, validation_config, device)
    model.eval()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    samples = [
        {"prompt": prompt, "continuation": generate(model, tokenizer, prompt, device, precision,
                                                   args.max_new_tokens, args.temperature, args.top_k, rng)}
        for prompt in PROMPTS
    ]
    report = {
        "checkpoint_sha256": sha256_file(args.checkpoint), "checkpoint_step": step,
        "data_fingerprint": streams.fingerprint, "tokenizer_sha256": sha256_file(args.tokenizer),
        "device": str(device), "precision": precision, "seed": args.seed,
        "validation_batches": args.validation_batches, "batch_size": training_config.batch_size,
        "sequence_length": training_config.sequence_length, "validation_loss": loss,
        "validation_perplexity": math.exp(loss), "temperature": args.temperature,
        "top_k": args.top_k, "max_new_tokens": args.max_new_tokens, "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
