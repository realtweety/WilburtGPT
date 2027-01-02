# WilburtGPT

A personal language model research project built with PyTorch. This repository collects the available earlier versions and tracks development of v6.

## Versions

| Version | Contents |
| --- | --- |
| [v1](v1/) | Initial model and fine-tuning scripts |
| [v2](v2/) | Model and fine-tuning scripts |
| [v3](v3/) | Model training script |
| v4 | Source not yet available in this workspace |
| [v5](v5/) | Pretraining, distributed training and dataset preparation scripts |
| [v6](v6/) | New locally trained General English model research project |
| [v7](v7/) | 152M-parameter General English pretraining experiment |

Large token caches, checkpoints and virtual environments are excluded from Git. Earlier scripts are preserved as historical versions and may require their original dependencies and locally generated data.

## v6 direction

Build a reproducible PyTorch pipeline for a roughly 50M–150M parameter decoder language model, pretrained and fine-tuned locally. Start with General English and a single RTX 4070 Ti SUPER. See [the v6 plan](v6/README.md).
