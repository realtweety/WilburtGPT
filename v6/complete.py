"""Interactively complete text with a locally pretrained WilburtGPT checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .evaluate import generate
from .model import ModelConfig, WilburtGPT
from .tokenizer_experiment import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Packed dataset manifest.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", help="Complete one prompt and exit")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.top_k < 1 or args.temperature <= 0:
        parser.error("Token count, top-k and temperature must be positive")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if sha256_file(args.manifest) != state["data_fingerprint"]:
        parser.error("Dataset manifest does not match checkpoint")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if sha256_file(args.tokenizer) != manifest["tokenizer_sha256"]:
        parser.error("Tokenizer does not match checkpoint")
    device = torch.device(args.device)
    precision = "bf16" if device.type == "cuda" else "fp32"
    model = WilburtGPT(ModelConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"])
    del state
    model.eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng = torch.Generator(device=device).manual_seed(args.seed)

    def complete(prompt):
        return generate(model, tokenizer, prompt, device, precision, args.max_new_tokens,
                        args.temperature, args.top_k, rng)

    if args.prompt is not None:
        print(args.prompt + complete(args.prompt))
        return
    print("WilburtGPT base completion. Enter a text prefix, or /quit to exit.")
    while True:
        try:
            prompt = input("\nPrefix> ")
            if prompt.strip() == "/quit":
                break
            if prompt.strip():
                print(prompt + complete(prompt), flush=True)
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
