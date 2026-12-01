import pytest

import rareeventestimation as ree


@pytest.mark.parametrize("solver", [ree.SIS, ree.ENKF])
def test_unknown_keyword_is_rejected(solver):
    # ENKF(is_distribution=...) used to be ignored without a word
    with pytest.raises(TypeError, match="is_distribution"):
        solver(is_distribution="GM")


def test_sis_keywords_and_defaults():
    assert vars(ree.SIS()) == {
        "num_chains_wrt_sample": 0.1,
        "burn_in": 0,
        "cvar_tgt": 1.0,
        "mixture_model": "GM",
        "num_comps": 1,
        "seed": None,
        "fixed_initial_sample": True,
        "verbose": False,
        "return_other": False,
    }
    options = {
        "num_chains_wrt_sample": 0.2,
        "burn_in": 2,
        "cvar_tgt": 2.0,
        "mixture_model": "aCS",
        "num_comps": 3,
        "seed": 4,
        "fixed_initial_sample": False,
        "verbose": True,
        "return_other": True,
    }
    assert vars(ree.SIS(**options)) == options


def test_enkf_keywords_and_defaults():
    assert vars(ree.ENKF()) == {
        "cvar_tgt": 1.0,
        "mixture_model": "GM",
        "num_steps": 100,
        "num_comps": 1,
        "localize": False,
        "seed": None,
    }
    options = {
        "cvar_tgt": 2.0,
        "mixture_model": "vMFNM",
        "num_steps": 10,
        "num_comps": 3,
        "localize": True,
        "seed": 4,
    }
    assert vars(ree.ENKF(**options)) == options
