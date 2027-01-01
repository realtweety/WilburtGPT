import importlib.util
import unittest

if not all(importlib.util.find_spec(name) for name in ("torch", "tokenizers")):
    raise unittest.SkipTest("Evaluation dependencies are not installed")

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from v6.evaluate import generate
from v6.model import ModelConfig, WilburtGPT
from v6.tokenizer_experiment import SPECIAL_TOKENS


class EvaluationTests(unittest.TestCase):
    def test_seeded_generation(self):
        tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(["A small town library."], trainers.BpeTrainer(
            vocab_size=300, special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
        torch.manual_seed(1)
        model = WilburtGPT(ModelConfig(vocab_size=tokenizer.get_vocab_size(), context_length=16,
                                      n_layers=1, d_model=16, n_heads=2, n_kv_heads=1, d_ff=32)).eval()
        def sample():
            return generate(model, tokenizer, "A town", torch.device("cpu"), "fp32", 4, 0.8, 10,
                            torch.Generator().manual_seed(123))
        self.assertEqual(sample(), sample())


if __name__ == "__main__":
    unittest.main()
