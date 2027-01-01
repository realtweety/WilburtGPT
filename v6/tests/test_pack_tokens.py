import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(name) for name in ("numpy", "tokenizers")):
    raise unittest.SkipTest("Token packing dependencies are not installed")

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from v6.pack_tokens import pack
from v6.prepare_corpus import prepare_corpus
from v6.tokenizer_experiment import SPECIAL_TOKENS


class PackingTests(unittest.TestCase):
    def test_document_boundaries_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text("".join(json.dumps({"text": f"English document {i}."}) + "\n"
                                      for i in range(200)), encoding="utf-8")
            prepare_corpus(source, root / "corpus", "fixture")
            tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            tokenizer.train_from_iterator(["English document 123."], trainers.BpeTrainer(
                vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=SPECIAL_TOKENS, show_progress=False))
            tokenizer.save(str(root / "tokenizer.json"))
            manifest = pack(root / "corpus", root / "tokenizer.json", root / "packed")
            for split in ("train", "validation"):
                tokens = np.fromfile(root / "packed" / f"{split}.bin", dtype=manifest["dtype"])
                self.assertEqual(len(tokens), manifest["splits"][split]["tokens"])
                self.assertEqual(tokens[0], tokenizer.token_to_id("<|bos|>"))
                self.assertEqual(tokens[-1], tokenizer.token_to_id("<|eos|>"))
                self.assertEqual(int((tokens == tokenizer.token_to_id("<|eos|>")).sum()),
                                 manifest["splits"][split]["documents"])


if __name__ == "__main__":
    unittest.main()
