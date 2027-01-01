"""Chat locally with an SFT checkpoint."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import ModelConfig, WilburtGPT
from .tokenizer_experiment import sha256_file
from .train import autocast_context


def append_user(history, text, tokenizer):
    eos = tokenizer.token_to_id("<|eos|>")
    return [*history, *tokenizer.encode("### User:\n", add_special_tokens=False).ids,
            *tokenizer.encode(text.strip(), add_special_tokens=False).ids, eos,
            *tokenizer.encode("### Assistant:\n", add_special_tokens=False).ids]


@torch.inference_mode()
def reply(model, tokenizer, history, device, rng, max_tokens=128, temperature=0.8, top_k=40):
    eos = tokenizer.token_to_id("<|eos|>")
    generated = []
    precision = "bf16" if device.type == "cuda" else "fp32"
    for _ in range(max_tokens):
        x = torch.tensor([history[-model.config.context_length:]], device=device)
        with autocast_context(device, precision):
            logits, _ = model(x)
        values, indices = torch.topk(logits[0, -1].float() / temperature, min(top_k, logits.shape[-1]))
        token = indices[torch.multinomial(values.softmax(-1), 1, generator=rng)].item()
        history.append(token)
        if token == eos:
            break
        generated.append(token)
    if not history or history[-1] != eos:
        history.append(eos)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    if min(args.max_new_tokens, args.top_k) < 1 or args.temperature <= 0:
        p.error("Token count, top-k and temperature must be positive")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if sha256_file(args.tokenizer) != state["tokenizer_sha256"]:
        p.error("Tokenizer does not match SFT checkpoint")
    device = torch.device(args.device)
    model = WilburtGPT(ModelConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"])
    del state
    model.eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng = torch.Generator(device=device).manual_seed(args.seed)
    history = [tokenizer.token_to_id("<|bos|>")]

    def respond(text):
        nonlocal history
        history = append_user(history, text, tokenizer)
        answer = reply(model, tokenizer, history, device, rng, args.max_new_tokens,
                       args.temperature, args.top_k)
        history = history[-model.config.context_length:]
        return answer

    if args.prompt is not None:
        print(respond(args.prompt))
        return
    print("WilburtGPT SFT chat. /reset clears history, /quit exits.")
    while True:
        try:
            text = input("You> ").strip()
            if text == "/quit":
                break
            if text == "/reset":
                history = [tokenizer.token_to_id("<|bos|>")]
            elif text:
                print("WilburtGPT>", respond(text), flush=True)
        except (EOFError, KeyboardInterrupt):
            print()
            break


if __name__ == "__main__":
    main()
