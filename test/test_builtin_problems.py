from copy import deepcopy

import numpy as np
import pytest

import rareeventestimation as ree

BUILTIN = [
    lambda: ree.prob_convex,
    lambda: ree.make_linear_problem(3),
    lambda: ree.make_fujita_rackwitz(3),
    lambda: ree.prob_nonlin_osc,
    lambda: ree.diffusion_problem,
    lambda: ree.make_flowrate_problem(4, 2**4),
]


@pytest.mark.parametrize("make_problem", BUILTIN)
def test_builtin_problem_is_vectorized(make_problem):
    # a copy, so the shared problems keep their sample
    prob = deepcopy(make_problem())
    assert prob.vectorized
    prob.set_sample(3, seed=1)
    x = prob.sample
    values = np.asarray(prob.lsf(x))
    assert values.shape == (3,)
    one_by_one = [prob.lsf(row) for row in x]
    assert np.allclose(values, one_by_one, rtol=1e-12, atol=0)
    assert np.asarray(prob.lsf(x[:1])).size == 1


def test_sis_evaluates_a_builtin_problem_in_batches():
    prob = ree.make_linear_problem(2)
    shapes = []
    lsf = prob.lsf

    def counting_lsf(x):
        shapes.append(np.shape(x))
        return lsf(x)

    prob.lsf = counting_lsf
    prob.set_sample(500, seed=1)
    sol = ree.SIS(seed=1, mixture_model="GM").solve(prob)
    assert sol.msg == "Success"
    assert shapes[0] == (500, 2)
    assert sum(s[0] for s in shapes) == sol.costs
    assert len(shapes) < sol.costs / 10
