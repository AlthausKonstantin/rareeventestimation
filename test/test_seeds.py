import numpy as np
import rareeventestimation as ree


def lsf(x):
    return -np.sum(x, axis=-1) / np.sqrt(x.shape[-1]) + 3.0


def solve_twice(make_solver):
    estimates = []
    for _ in range(2):
        prob = ree.NormalProblem(lsf, 2, 300)
        prob.set_sample(300, seed=3)
        estimates.append(make_solver().solve(prob).prob_fail_hist[-1])
    return estimates


def test_vmfnm_samplers_follow_the_seed():
    # vMFNM_sample used a generator that was created at import time
    for make_solver in [
        lambda: ree.SIS(seed=1, mixture_model="vMFNM"),
        lambda: ree.ENKF(seed=1, mixture_model="vMFNM"),
    ]:
        first, second = solve_twice(make_solver)
        assert np.isfinite(first)
        assert first == second
