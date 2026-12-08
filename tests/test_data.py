from efb.data import IGNORE_INDEX, count_trained_tokens, pad_batch, tokenize_example


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [1, 2, 3]  # stands in for "<user>prompt<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + i for i in range(len(text.split()))]}


def test_only_response_tokens_are_trained():
    feat = tokenize_example({"prompt": "p", "response": "a b c"}, FakeTokenizer(), max_len=100)
    assert feat["input_ids"] == [1, 2, 3, 10, 11, 12, 99]
    assert feat["labels"] == [IGNORE_INDEX] * 3 + [10, 11, 12, 99]
    assert count_trained_tokens([feat]) == 4


def test_truncation_keeps_lengths_aligned():
    feat = tokenize_example({"prompt": "p", "response": "a b c d e"}, FakeTokenizer(), max_len=5)
    assert len(feat["input_ids"]) == len(feat["labels"]) == 5


def test_pad_batch_masks_padding():
    feats = [{"input_ids": [1, 2, 3], "labels": [IGNORE_INDEX, 2, 3]},
             {"input_ids": [4], "labels": [4]}]
    b = pad_batch(feats, pad_id=0)
    assert b["input_ids"][1] == [4, 0, 0]
    assert b["labels"][1] == [4, IGNORE_INDEX, IGNORE_INDEX]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
