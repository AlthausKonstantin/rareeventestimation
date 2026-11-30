import numpy as np
import pytest
import rareeventestimation as ree


def test_cbree_lowdim():
    for p in ree.problems_lowdim:
        p.set_sample(5000, seed=5000)
        cbree = ree.CBREE(seed=1, divergence_check=False, verbose=True)
        sol = cbree.solve(p)
        assert sol.get_rel_err(p)[-1] < 0.08, f"Error too large for {p.name}"


@pytest.mark.slow(reason="Ressource intense")
def test_cbree_high():
    # A single seed decides about pass or fail by luck.
    # Judge the method by the median error over several seeds instead.
    for make_problem in [ree.make_fujita_rackwitz, ree.make_linear_problem]:
        errors = []
        for seed in range(1, 6):
            p = make_problem(50)
            p.set_sample(5000, seed=5000 + seed)
            cbree = ree.CBREE(
                seed=seed,
                resample=True,
                mixture_model="vMFNM",
                # cvar_tgt=3,
                verbose=True,
            )
            sol = cbree.solve(p)
            errors.append(sol.get_rel_err(p)[-1])
        assert np.median(errors) < 0.08, f"Error too large for {p.name}"
