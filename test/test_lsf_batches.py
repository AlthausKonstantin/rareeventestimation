"""SIS and EnKF must call a vectorized lsf with batches, not one point at a time."""

import numpy as np
import rareeventestimation as ree


class CountingLsf:
    """Vectorized linear lsf that remembers the shape of every call."""

    def __init__(self, beta=3.0):
        self.beta = beta
        self.shapes = []

    def __call__(self, x):
        x = np.asarray(x)
        self.shapes.append(x.shape)
        return -np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + self.beta


def solve_counting(solver, n=500, d=2):
    lsf = CountingLsf()
    prob = ree.NormalProblem(lsf, d, n, vectorized=True)
    prob.set_sample(n, seed=1)
    lsf.shapes.clear()
    sol = solver.solve(prob)
    assert sol.msg == "Success", sol.msg
    return sol, lsf.shapes


def test_sis_gm_evaluates_one_batch_per_mcmc_step():
    # 500 samples and 10 % chains: 50 chains of length 10
    sol, shapes = solve_counting(ree.SIS(seed=1, mixture_model="GM"))
    assert shapes[0] == (500, 2)
    assert set(shapes[1:]) == {(50, 2)}
    assert (len(shapes) - 1) % 10 == 0
    assert sol.costs == sum(s[0] for s in shapes)


def test_sis_acs_evaluates_one_batch_per_group_and_step():
    # 50 chains, adapted after every 10 chains: 5 groups of 10 chains,
    # each takes 10 steps together
    sol, shapes = solve_counting(ree.SIS(seed=1, mixture_model="aCS"))
    assert shapes[0] == (500, 2)
    assert set(shapes[1:]) == {(10, 2)}
    assert (len(shapes) - 1) % 50 == 0
    assert sol.costs == sum(s[0] for s in shapes)


def test_sis_vmfnm_evaluates_one_batch_per_mcmc_step():
    sol, shapes = solve_counting(ree.SIS(seed=1, mixture_model="vMFNM"))
    assert shapes[0] == (500, 2)
    assert set(shapes[1:]) == {(50, 2)}
    assert (len(shapes) - 1) % 10 == 0
    assert sol.costs == sum(s[0] for s in shapes)


def test_enkf_only_evaluates_whole_ensembles():
    for m in ["GM", "vMFNM"]:
        sol, shapes = solve_counting(ree.ENKF(seed=1, mixture_model=m))
        # initial ensemble, one per iteration, and the final importance sample
        assert shapes == [(500, 2)] * (sol.num_steps + 2)
        assert sol.costs == 500 * len(shapes)


def lsf_point_returns_array(x):
    """Returns shape (1,) for a single point, shape (n,) for n points."""
    x = np.asarray(x)
    if x.ndim == 1:
        return np.array([-np.sum(x) / np.sqrt(len(x)) + 3.0])
    return -np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + 3.0


def test_enkf_works_with_an_lsf_that_returns_arrays_for_points():
    # on master the final step stopped with
    # "setting an array element with a sequence."
    for m in ["GM", "vMFNM"]:
        prob = ree.NormalProblem(lsf_point_returns_array, 2, 300)
        prob.set_sample(300, seed=3)
        sol = ree.ENKF(seed=1, mixture_model=m).solve(prob)
        assert sol.msg == "Success", f"{m}: {sol.msg}"
        assert 0 < sol.prob_fail_hist[-1] < 1


def lsf_rows_returns_column(x):
    """Returns shape (n, 1) for n points."""
    return (-np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + 3.0)[:, None]


def test_enkf_works_with_an_lsf_that_returns_a_column():
    # on master: "cannot reshape array of size 600 into shape (2,1)"
    for m in ["GM", "vMFNM"]:
        prob = ree.NormalProblem(lsf_rows_returns_column, 2, 300)
        prob.set_sample(300, seed=3)
        sol = ree.ENKF(seed=1, mixture_model=m).solve(prob)
        assert sol.msg == "Success", f"{m}: {sol.msg}"
        assert 0 < sol.prob_fail_hist[-1] < 1
