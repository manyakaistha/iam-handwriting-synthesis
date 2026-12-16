import numpy as np
import pytest
import torch

from iamhw.transformer import HandwritingTransformer
from iamhw.transformer_sampler import TransformerSampler

CHARSET = "abc "


def make(**kw):
    torch.manual_seed(3)
    model = HandwritingTransformer(len(CHARSET) + 1, d=32, heads=4, enc_layers=1, dec_layers=1, ffn=64,
                                   dropout=0.0, components=3, align_layer=0, gauss=True, gauss_components=2)
    return TransformerSampler(model, CHARSET, mean=[0.0, 0.0], std=[1.0, 1.0],
                              stop_threshold=2.0, **kw)  # threshold > 1: never stops early


def test_same_seed_identical_strokes():
    s = make()
    a = s.sample("abc", seed=5, max_steps=20)
    b = s.sample("abc", seed=5, max_steps=20)
    np.testing.assert_array_equal(a["strokes_raw"], b["strokes_raw"])
    np.testing.assert_array_equal(a["attention"], b["attention"])


def test_different_seed_differs():
    s = make()
    a = s.sample("abc", seed=5, max_steps=20)
    b = s.sample("abc", seed=6, max_steps=20)
    assert not np.array_equal(a["strokes_raw"], b["strokes_raw"])


@pytest.mark.parametrize("cap", [1, 7, 20])
def test_max_steps_respected(cap):
    out = make().sample("abc", seed=1, max_steps=cap)
    assert out["strokes_raw"].shape == (cap, 3)
    assert out["metrics"]["steps"] == cap and out["metrics"]["hit_cap"]
    assert np.isfinite(out["strokes_raw"]).all()


def test_reject_retries_stay_deterministic():
    s = make(reject_retries=2, repetition_guard=True)
    a = s.sample("ab", seed=9, max_steps=12)
    b = s.sample("ab", seed=9, max_steps=12)
    np.testing.assert_array_equal(a["strokes_raw"], b["strokes_raw"])
    assert a["metrics"]["retry_count"] <= 2


def test_invalid_options_rejected():
    with pytest.raises(ValueError):
        make(reject_retries=9)
