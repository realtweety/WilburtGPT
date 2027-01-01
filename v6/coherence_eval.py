"""Compare checkpoints on fixed direct-answer prompts and two SFT validation sets."""
import argparse
import json
from pathlib import Path
import re

import torch
from tokenizers import Tokenizer
from .chat import append_user, reply
from .model import ModelConfig, WilburtGPT
from .sft_train import SFTConfig, SFTData, validate
from .tokenizer_experiment import sha256_file

# Keywords are coarse checks and require human review for correctness.
PROMPTS = [
    ("Hello!", None),
    ("What is the capital of France?", "paris"),
    ("What is 2 + 3? Give just the answer.", "5"),
    ("Which planet is known as the Red Planet?", "mars"),
    ("What color is a ripe banana?", "yellow"),
    ("How many days are in a week?", "seven|7"),
    ("What is the difference between a river and a lake?", None),
    ("Explain why the sky looks blue in one sentence.", None),
    ("Give three tips for learning a new language.", None),
    ("Write a short story about a lost umbrella.", None),
    ("Summarize the benefits of keeping a journal in two sentences.", None),
    ("Once upon a time", None),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH")
    p.add_argument("--data", action="append", required=True, help="NAME=PATH")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    datasets = {}
    for item in args.data:
        name, path = item.split("=", 1)
        datasets[name] = SFTData(path, 1024)
        if datasets[name].manifest["tokenizer_sha256"] != sha256_file(args.tokenizer):
            p.error("Dataset tokenizer mismatch")
    device = torch.device("cuda:0")
    cfg = SFTConfig()
    results = {}
    for item in args.checkpoint:
        name, path = item.split("=", 1)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("tokenizer_sha256", sha256_file(args.tokenizer)) != sha256_file(args.tokenizer):
            p.error("Checkpoint tokenizer mismatch")
        model = WilburtGPT(ModelConfig(**state["model_config"])).to(device)
        model.load_state_dict(state["model"])
        del state
        losses = {key: validate(model, data, cfg, device) for key, data in datasets.items()}
        model.eval()
        samples = []
        for prompt, expected in PROMPTS:
            history = append_user([tokenizer.token_to_id("<|bos|>")], prompt, tokenizer)
            rng = torch.Generator(device=device).manual_seed(123)
            answer = reply(model, tokenizer, history, device, rng, max_tokens=64, temperature=0.8)
            match = bool(re.search(r"\b(?:" + expected + r")\b", answer, re.I)) if expected else None
            samples.append({"prompt": prompt, "answer": answer, "keyword_match": match})
        results[name] = {"validation_response_loss": losses, "samples": samples,
                         "keyword_matches": sum(s["keyword_match"] is True for s in samples),
                         "keyword_questions": sum(s["keyword_match"] is not None for s in samples)}
        del model
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: {x:y for x,y in v.items() if x != "samples"}
                      for k,v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
