"""Tests for StringMatcher (Levenshtein + Jaccard)."""

import pytest

from puripyts import StringMatcher


def test_levenshtein_identical_strings():
    assert StringMatcher().levenshtein("hello", "hello") == 0


def test_levenshtein_one_substitution():
    assert StringMatcher().levenshtein("cat", "bat") == 1


def test_levenshtein_insertion():
    assert StringMatcher().levenshtein("cat", "cats") == 1


def test_levenshtein_classic_example():
    # textbook example used in most Levenshtein explanations
    assert StringMatcher().levenshtein("kitten", "sitting") == 3


def test_levenshtein_empty_strings():
    m = StringMatcher()
    assert m.levenshtein("", "") == 0
    assert m.levenshtein("", "abc") == 3
    assert m.levenshtein("abc", "") == 3


def test_levenshtein_case_insensitive_by_default():
    assert StringMatcher().levenshtein("Cat", "cat") == 0


def test_levenshtein_case_sensitive_when_asked():
    m = StringMatcher(case_sensitive=True)
    assert m.levenshtein("Cat", "cat") == 1


def test_levenshtein_ratio_identical_is_one():
    assert StringMatcher().levenshtein_ratio("same", "same") == 1.0


def test_levenshtein_ratio_completely_different():
    m = StringMatcher()
    ratio = m.levenshtein_ratio("abc", "xyz")
    assert 0 <= ratio < 0.5


def test_jaccard_identical_is_one():
    assert StringMatcher().jaccard("hello", "hello") == 1.0


def test_jaccard_no_overlap():
    assert StringMatcher().jaccard("aa", "zz") == 0.0


def test_jaccard_empty_vs_empty():
    assert StringMatcher().jaccard("", "") == 1.0


def test_similarity_is_between_zero_and_one():
    score = StringMatcher().similarity("hello world", "helo wrld")
    assert 0 <= score <= 1


def test_is_match_true_for_near_identical():
    assert StringMatcher().is_match("Ana Cruz", "ana cruz ", threshold=0.8)


def test_is_match_false_for_unrelated_strings():
    assert not StringMatcher().is_match("Ana Cruz", "Xyz Corp", threshold=0.8)


def test_cluster_groups_similar_values():
    matcher = StringMatcher()
    values = ["n/a", "N/A", "NA", "not applicable", "active", "Active"]
    mapping = matcher.cluster(values, threshold=0.8)
    # n/a and N/A should land in the same cluster
    assert mapping["n/a"] == mapping["N/A"]
    # "not applicable" is too different in length/shape to join that cluster
    assert mapping["not applicable"] == "not applicable"
    assert mapping["active"] == mapping["Active"]


def test_cluster_every_value_appears_in_the_mapping():
    values = ["a", "b", "c"]
    mapping = StringMatcher().cluster(values, threshold=0.99)
    assert set(mapping.keys()) == set(values)


def test_invalid_ngram_size_rejected():
    with pytest.raises(ValueError):
        StringMatcher(ngram_size=0)


def test_repr_and_eq():
    a, b = StringMatcher(), StringMatcher()
    assert a == b
    assert a != StringMatcher(case_sensitive=True)
    assert "StringMatcher" in repr(a)
