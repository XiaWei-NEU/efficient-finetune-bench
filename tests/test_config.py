import pytest

from efb import METHODS
from efb.config import load_config


def test_every_method_config_loads():
    for m in METHODS:
        cfg = load_config(m)
        assert cfg["method"] == m and "learning_rate" in cfg and cfg["lora"]["r"] > 0


def test_shared_settings_are_identical_across_methods():
    keys = ["model_name", "dataset", "max_seq_length", "num_train_epochs",
            "per_device_train_batch_size", "gradient_accumulation_steps", "seed"]
    first = load_config(METHODS[0])
    for m in METHODS[1:]:
        cfg = load_config(m)
        assert all(cfg[k] == first[k] for k in keys)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        load_config("nope")
