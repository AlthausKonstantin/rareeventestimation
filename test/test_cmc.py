import numpy as np
import rareeventestimation as ree


def test_cmc():
    num_runs = 100000
    solver = ree.CMC(num_runs, seed=1, verbose=True)
    sol = solver.solve(ree.prob_convex)
    assert sol.get_rel_err(ree.prob_convex) < 0.01


def lsf_lin(x):
    return -np.sum(x, axis=-1) / np.sqrt(2) + 2.0


def test_cmc_rejects_one_value_for_all_points():
    # np.sum without an axis returns one number for the whole batch
    prob = ree.NormalProblem(lambda x: -np.sum(x) / np.sqrt(2) + 2.0, 2, 10)
    sol = ree.CMC(1000, seed=1, verbose=False).solve(prob)
    assert "returned 1 values for 1000 points" in sol.msg
    assert np.isnan(sol.prob_fail_hist).all()


def test_cmc_accepts_a_column():
    sols = []
    for lsf in [lsf_lin, lambda x: lsf_lin(x)[:, None]]:
        prob = ree.NormalProblem(lsf, 2, 10)
        sols.append(ree.CMC(3000, seed=1, verbose=False).solve(prob))
    assert sols[1].msg == "Success"
    assert sols[0].prob_fail_hist[-1] == sols[1].prob_fail_hist[-1]


def test_cmc_stops_at_the_first_failing_batch():
    calls = []

    def broken_lsf(x):
        calls.append(x.shape)
        raise RuntimeError("lsf is broken")

    prob = ree.NormalProblem(broken_lsf, 2, 10)
    sol = ree.CMC(5 * 2**10, seed=1, verbose=False).solve(prob)
    assert len(calls) == 1
    assert "lsf is broken" in sol.msg
    assert np.isnan(sol.prob_fail_hist).all()
