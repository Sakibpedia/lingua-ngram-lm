import pytest

from lingua_ngram_lm import log_probability, perplexity, sample, train


CORPUS = "the quick brown fox jumps over the lazy dog. " * 4


def test_train_builds_table():
    model = train(CORPUS)
    assert model["n"] == 3
    assert model["table"]


def test_probabilities_are_log_and_negative():
    model = train(CORPUS)
    assert log_probability(model, "th", "e") <= 0


def test_invalid_n():
    with pytest.raises(ValueError):
        train(CORPUS, n=0)


def test_trained_text_has_finite_perplexity():
    model = train(CORPUS)
    assert 0 < perplexity(model, "the quick brown fox") < 10000


def test_empty_text_perplexity():
    assert perplexity(train(CORPUS), "") == float("inf")


def test_sample_is_reproducible():
    model = train(CORPUS)
    assert sample(model, 20, seed=3) == sample(model, 20, seed=3)
