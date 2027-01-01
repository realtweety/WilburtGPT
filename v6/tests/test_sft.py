import importlib.util
import unittest

if not all(importlib.util.find_spec(x) for x in ("torch", "tokenizers")):
    raise unittest.SkipTest("SFT dependencies unavailable")

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from v6.sft_data import encode_conversation
from v6.tokenizer_experiment import SPECIAL_TOKENS


class SFTMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        cls.tokenizer.train_from_iterator(["### User:\nhello ### Assistant:\nworld"], trainers.BpeTrainer(
            vocab_size=300, special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))

    def test_assistant_only_mask(self):
        messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
        row = encode_conversation(messages, self.tokenizer, 100)
        first = next(i for i, label in enumerate(row["labels"]) if label != -100)
        self.assertTrue(all(x == -100 for x in row["labels"][:first]))
        self.assertEqual(row["labels"][first:], row["ids"][first:])
        self.assertEqual(row["labels"][-1], self.tokenizer.token_to_id("<|eos|>"))
        self.assertIsNone(encode_conversation(messages, self.tokenizer, 2))

    def test_rejects_invalid_roles(self):
        self.assertIsNone(encode_conversation([{"role": "assistant", "content": "hello"}],
                                              self.tokenizer, 100))


if __name__ == "__main__":
    unittest.main()
