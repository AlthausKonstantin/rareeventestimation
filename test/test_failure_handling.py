import numpy as np
import rareeventestimation as ree


def broken_lsf(x):
    raise RuntimeError("lsf is broken")


def test_sis_returns_solution_if_lsf_fails():
    problem = ree.NormalProblem(broken_lsf, 2, 100)
    solution = ree.SIS(seed=1, mixture_model="GM").solve(problem)
    assert "lsf is broken" in solution.msg
    assert np.isnan(solution.prob_fail_hist).all()


def test_enkf_returns_solution_if_lsf_fails():
    problem = ree.NormalProblem(broken_lsf, 2, 100)
    solution = ree.ENKF(seed=1).solve(problem)
    assert "lsf is broken" in solution.msg
    assert np.isnan(solution.prob_fail_hist).all()
