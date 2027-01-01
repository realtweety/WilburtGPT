# WilburtGPT v6

## Research goal

Train a small General English language model from scratch on local hardware, then supervised fine-tune it for instruction following.

## Proposed baseline

- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU and grouped-query attention
- Approximately 88M parameters with a tied 16K vocabulary embedding
- 12 layers, width 768, 12 attention heads, 4 KV heads, FFN width 2048
- Context length 1024, AdamW and BF16 where supported
- Primary device is the RTX 4070 Ti SUPER 16GB

## First experiments

1. Prepare a small, documented English corpus with document-level train and validation splits.
2. Train byte-level BPE tokenizers with 8K, 16K and 32K vocabularies on the same training sample.
3. Compare compression, vocabulary usage and encoding speed on held-out text.
4. Implement and test the model before starting a short training run.

This is a proposed design. Implementation and experiments are pending.
