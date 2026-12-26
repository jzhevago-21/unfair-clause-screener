"""Small checks of the helper functions, with answers worked out by hand."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import closeness_to_unfair, distance_from_typical, match_key  # noqa: E402


def test_match_key_ignores_case_spaces_and_punctuation():
    assert match_key("We may, at ANY time , terminate.") == match_key("we may at any time terminate")
    assert match_key("30 days") != match_key("60 days")


def test_distance_from_typical():
    train = np.array([[1, 0], [0, 1]])
    result = distance_from_typical(np.array([[2, 2], [1, -1]]), train)
    assert np.allclose(result, [0, 1])


def test_closeness_uses_only_the_k_nearest():
    flagged = np.array([[1, 0], [0, 1], [-1, 0]])
    clause = np.array([[3, 0]])
    assert np.allclose(closeness_to_unfair(clause, flagged, 1), 1)
    assert np.allclose(closeness_to_unfair(clause, flagged, 2), 0.5)


def test_words_unknown_to_word2vec_do_not_crash():
    assert np.allclose(distance_from_typical(np.zeros((1, 2)), np.eye(2)), 1)


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("passed:", name)
