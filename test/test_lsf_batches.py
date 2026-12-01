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
