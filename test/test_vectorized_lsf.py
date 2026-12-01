import numpy as np
import rareeventestimation as ree
from rareeventestimation.problem.problem import Vectorizer


class CountingLsf:
    """Vectorized linear lsf that remembers the shape of every call."""

    def __init__(self, beta=3.0):
        self.beta = beta
        self.shapes = []

    def __call__(self, x):
        x = np.asarray(x)
        self.shapes.append(x.shape)
        return -np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + self.beta


def test_problems_are_not_vectorized_by_default():
    assert ree.NormalProblem(CountingLsf(), 2, 10).vectorized is False
    assert ree.NormalProblem(CountingLsf(), 2, 10, vectorized=True).vectorized


def test_vectorizer_passes_arrays_to_a_vectorized_lsf():
    lsf = CountingLsf()
    x = np.random.default_rng(1).standard_normal((50, 3))
    values = Vectorizer(lsf, 3, vectorized=True)(x)
    assert lsf.shapes == [(50, 3)]
    np.testing.assert_allclose(values, CountingLsf()(x))


def test_vectorizer_calls_a_plain_lsf_once_per_row():
    lsf = CountingLsf()
    x = np.random.default_rng(1).standard_normal((50, 3))
    values = Vectorizer(lsf, 3)(x)
    assert lsf.shapes == [(3,)] * 50
    np.testing.assert_allclose(values, CountingLsf()(x))


def test_sis_evaluates_the_initial_sample_in_one_call():
    lsf = CountingLsf()
    prob = ree.NormalProblem(lsf, 2, 500, vectorized=True)
    prob.set_sample(500, seed=1)
    lsf.shapes.clear()
    sol = ree.SIS(seed=1, mixture_model="GM").solve(prob)
    assert sol.msg == "Success"
    assert lsf.shapes[0] == (500, 2)


def lsf_rows_only(x):
    """Vectorized lsf that fails for a 1-d array."""
    assert x.ndim == 2
    return -np.sum(x, axis=1) / np.sqrt(x.shape[1]) + 3.0


def test_a_vectorized_lsf_only_gets_2d_arrays():
    vec = Vectorizer(lsf_rows_only, 2, vectorized=True)
    assert vec(np.array([1.0, 1.0])) == lsf_rows_only(np.ones((1, 2)))[0]
    for m in ["GM", "aCS", "vMFNM"]:
        prob = ree.NormalProblem(lsf_rows_only, 2, 300, vectorized=True)
        prob.set_sample(300, seed=3)
        sol = ree.SIS(seed=1, mixture_model=m).solve(prob)
        assert sol.msg == "Success", f"{m}: {sol.msg}"


def lsf_point_returns_array(x):
    """Not vectorized, and returns shape (1,) instead of a float."""
    return np.array([-np.sum(x) / np.sqrt(len(x)) + 3.0])


def lsf_rows_returns_column(x):
    """Vectorized, but returns shape (n, 1) instead of (n,)."""
    return (-np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + 3.0)[:, None]


def test_vectorizer_returns_one_value_per_row():
    x = np.random.default_rng(2).standard_normal((20, 2))
    expected = -np.sum(x, axis=-1) / np.sqrt(2) + 3.0
    for vec in [
        Vectorizer(lsf_point_returns_array, 2),
        Vectorizer(lsf_rows_returns_column, 2, vectorized=True),
    ]:
        values = vec(x)
        assert values.shape == (20,)
        np.testing.assert_allclose(values, expected)


def test_vectorizer_complains_about_the_wrong_number_of_values():
    vec = Vectorizer(lambda x: np.zeros(3), 2, vectorized=True)
    try:
        vec(np.zeros((5, 2)))
    except ValueError as e:
        assert "3 values for 5 points" in str(e)
    else:
        raise AssertionError("no ValueError")


def test_sis_works_with_an_lsf_that_returns_arrays():
    # on master all three samplers returned nan with "'p' must be 1-dimensional"
    for lsf, vectorized in [
        (lsf_point_returns_array, False),
        (lsf_rows_returns_column, True),
    ]:
        for m in ["GM", "aCS", "vMFNM"]:
            prob = ree.NormalProblem(lsf, 2, 300, vectorized=vectorized)
            prob.set_sample(300, seed=3)
            sol = ree.SIS(seed=1, mixture_model=m).solve(prob)
            assert sol.msg == "Success", f"{m}: {sol.msg}"
            assert 0 < sol.prob_fail_hist[-1] < 1
