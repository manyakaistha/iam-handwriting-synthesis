import math

from text_scores import levenshtein, normalize_text, score_text


def test_levenshtein_basic():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3 and levenshtein("abc", "") == 3
    assert levenshtein("same", "same") == 0
    assert levenshtein("flaw", "lawn") == levenshtein("lawn", "flaw") == 2


def test_normalize_text():
    assert normalize_text("  Hello \t WORLD\n") == "hello world"


def test_cer_arithmetic():
    s = score_text("helo world", "hello world")  # one deletion in 11 reference chars
    assert math.isclose(s["cer_raw"], 1 / 11) and math.isclose(s["cer_norm"], 1 / 11)
    assert math.isclose(s["wer_norm"], 1 / 2)


def test_case_and_space_normalisation_only_in_norm():
    s = score_text("Hello  World", "hello world")
    assert s["cer_raw"] > 0 and s["cer_norm"] == 0.0 and s["wer_norm"] == 0.0


def test_empty_reference_does_not_divide_by_zero():
    s = score_text("abc", "")
    assert math.isclose(s["cer_raw"], 3.0) and math.isclose(s["wer_norm"], 1.0)
    assert score_text("", "")["cer_raw"] == 0.0
