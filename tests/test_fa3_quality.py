"""Lock the scoring rules separately from any generated answers."""

import json

import pytest
import torch

from benchmarks.fa3_quality import CASES, compare, score


def test_balanced_fixture():
    assert len({case for case, _, _ in CASES}) == 16
    for language in ("en", "zh"):
        assert sum(name.startswith(language + "-") for name, _, _ in CASES) == 8
    for _, _, target in CASES:
        assert score(target if isinstance(target, str) else json.dumps(target), target)
        assert not score("", target)


def test_text_and_json():
    assert score("  Oslo\n", "Oslo")
    assert not score("Oslo.", "Oslo")
    assert score('{"n": 1, "city": "Oslo"}', {"city": "Oslo", "n": 1})
    assert not score('{"n": 123, "n": 1}', {"n": 1})
    assert not score("[true]", [1])
    assert not score("[1.0]", [1])
    assert not score("the answer is [2]", [2])
    assert not score("[2]", ["2"])


def test_kl_only_for_identical_prompt_scores():
    ref = torch.tensor([[2, 1], [-1, 0]], dtype=torch.float32)
    same = compare(ref, ref)
    assert same == {"top1": [0, 1], "kl_nats": [0.0, 0.0], "max_abs": 0.0}
    other = ref.clone()
    other[1, 0] = 1
    diff = compare(ref, other)
    assert diff["top1"] == [0, 0] and diff["kl_nats"][1] > 0.0 and diff["max_abs"] == 2.0
    with pytest.raises(ValueError):
        compare(ref, ref + 1)
    other[1, 0] = float("nan")
    with pytest.raises(ValueError):
        compare(ref, other)
