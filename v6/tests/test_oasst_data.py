import unittest

from v6.oasst_data import acceptable, paths


def message(key, role, parent=None, **kwargs):
    return {"message_id": key, "role": role, "parent_id": parent,
            "lang": "en", "text": key, **kwargs}


class OASSTPathTests(unittest.TestCase):
    def test_ranked_path_and_incomplete_turn(self):
        rows = [message("root", "prompter"),
                message("low", "assistant", "root", rank=1),
                message("high", "assistant", "root", rank=0),
                message("follow", "prompter", "high")]
        result = list(paths(rows))
        self.assertEqual(result, [("root", [{"role": "user", "content": "root"},
                                           {"role": "assistant", "content": "high"}])])

    def test_rejected_branch_does_not_enter_path(self):
        rows = [message("root", "prompter"),
                message("bad", "assistant", "root", rank=0, synthetic=True),
                message("good", "assistant", "root", rank=1)]
        self.assertEqual(list(paths(rows))[0][1][-1]["content"], "good")
        self.assertFalse(acceptable(message("other", "assistant", lang="de")))
        self.assertFalse(acceptable(message("flag", "assistant",
            labels={"toxicity": {"count": 1, "value": 0.9}})))


if __name__ == "__main__":
    unittest.main()
