"""Compare base and SFT checkpoints on held-out responses and fixed prompts."""
import argparse
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .chat import append_user, reply
from .model import ModelConfig, WilburtGPT
from .sft_train import SFTConfig, SFTData, validate
from .tokenizer_experiment import sha256_file

PROMPTS = [
    "Explain why the sky looks blue in simple terms.",
    "Write a short story about a lost umbrella.",
    "What is the difference between a river and a lake?",
    "Give three tips for learning a new language.",
    "Summarize the benefits of keeping a journal in two sentences.",
    "What is the capital of France?",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--sft", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    data = SFTData(args.data, 1024)
    if sha256_file(args.tokenizer) != data.manifest["tokenizer_sha256"]:
        p.error("Tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    device = torch.device(args.device)
    cfg = SFTConfig(device=str(device), precision="bf16" if device.type == "cuda" else "fp32")
    results = {}
    for name, path in (("base", args.base), ("sft", args.sft)):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if name == "sft" and state["data_fingerprint"] != data.fingerprint:
            p.error("SFT data mismatch")
        model = WilburtGPT(ModelConfig(**state["model_config"])).to(device)
        model.load_state_dict(state["model"])
        del state
        loss = validate(model, data, cfg, device)
        model.eval()
        samples = []
        for prompt in PROMPTS:
            rng = torch.Generator(device=device).manual_seed(123)
            history = append_user([tokenizer.token_to_id("<|bos|>")], prompt, tokenizer)
            answer = reply(model, tokenizer, history, device, rng, max_tokens=96)
            samples.append({"prompt": prompt, "response": answer})
        results[name] = {"response_loss": loss, "response_perplexity": math.exp(loss),
                         "checkpoint_sha256": sha256_file(path), "samples": samples}
        del model
    report = {"validation_seed": 42, "generation_seed": 123, "validation_examples": min(128, len(data.rows["validation"])),
              "format": "same assistant-only masked UltraChat validation examples", "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({name: {k:v for k,v in r.items() if k != "samples"}
                      for name,r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
