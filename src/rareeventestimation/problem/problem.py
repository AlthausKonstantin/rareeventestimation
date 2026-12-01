"""Class for problem formulation."""
from typing import Callable

from numpy import (
    apply_along_axis,
    array,
    asarray,
    ndarray,
    ndenumerate,
    zeros,
    nan,
    prod,
    eye,
)

from rareeventestimation.era.ERANataf import ERANataf
from rareeventestimation.era.ERADist import ERADist
from rareeventestimation.utilities import gaussian_logpdf


class Problem:
    """ "The Problem class formulates a rare event estimation problem."""

    def __init__(
        self,
        lsf: Callable,
        e_fun: Callable,
        sample: ndarray,
        sample_gen=None,
        prob_fail_true=None,
        mpp=None,
        eranataf_dist=None,
        hints=None,
        name=None,
        vectorized=False,
    ):
        """
        Make an instance of the Problem class.

        Args:
            lsf (Callable):  Handle to limit state function.
            e_fun (Callable): Energy function of the  distribution of the states, i.e. the negative logarithm of the state pdf without normalization.
            sample (ndarray): Sample of the states' distribution. Each row is one sample
            sample_gen ([calable], optional): Handle to generate a sample of states' distribution. Takes sample size as its only argument and an optional seed. Defaults to None.
            prob_fail_true ([float], optional): True probability of failure. If provided error plots can be made. Defaults to None.
            eranataf_dist ([type], optional): Target distribution as an instance of the ERANataf class. Defaults to None.
            hints (dict, optional): Dictionary with keyword arguments for solver
            name (str,optional): Name of problem for stringification
            vectorized (bool, optional): Whether `lsf` accepts a 2-d array of shape `(n, d)`
                and returns the `n` values of its rows. Then SIS passes whole batches of
                points to `lsf` instead of one point at a time, and `lsf` only gets 2-d
                arrays. Defaults to False.
        """
        self.lsf = lsf
        self.vectorized = vectorized
        self.e_fun = e_fun
        self.sample = sample
        self.prob_fail_true = prob_fail_true
        self.mpp = mpp
        if sample_gen is not None:
            self.sample_gen = sample_gen
        if isinstance(eranataf_dist, ERANataf):
            self.eranataf_dist = eranataf_dist
        if isinstance(hints, dict):
            self.hints = hints
        else:
            self.hints = {}
        if name is None:
            self.name = f"Unnamed Problem at {id(self)}"
        else:
            self.name = name

    def set_sample(self, arg, seed=None):
        """Reset self.sample.

        Args:
            arg ([int] or [ndarray]): If int, try to call self.sample_gen. If ndarray,
            assume arg to be collection of samples. Each row is one sample
            ssed (optional): provides the seed to sample_gen.
        """
        if isinstance(arg, int):
            assert hasattr(
                self, "sample_gen"
            ), "Problem has no sample generator. Provide a sample as a ndarray!"
            self.sample = self.sample_gen(arg, seed=seed)
        elif isinstance(arg, ndarray) and (arg.shape[-1] == self.sample.shape[-1]):
            self.sample = arg
        else:
            print("arg is no integer or sample of correct dimension.")
        return self


class NormalProblem(Problem):
    """This class defines a special kind of rare event estimation problem.
    It assumes that the lsf operates on the standard normal space.
    Thus the energy function and the sample distrubtion are known (standard normal).
    """

    def __init__(
        self,
        lsf: Callable,
        dim: int,
        sample_size: int,
        prob_fail_true=None,
        mpp=None,
        hints=None,
        name=None,
        vectorized=False,
    ):
        """
        Constructor if distribution is standard normal.

        Args:
            lsf (Callable): Handle to limit state function.
            dim (int): Dimension of the multivariate normal distribution.
            sample_size (int): Initial sample size.
            prob_fail_true (optional): True probability of failure. Defaults to None.
                Can be used for performance evaluations in postprocessing.
            mpp (optional): Most probable point of failure. Defaults to None.
                Can be used for performance evaluations in postprocessing.
            hints (dict, optional): Dictionary with keyword arguments for solver.
            name (str,optional): Name of problem for stringification.
            vectorized (bool, optional): Whether `lsf` accepts a 2-d array of shape `(n, d)`
                and returns the `n` values of its rows. Defaults to False.
        """

        # Define distribution as an ERANataf
        marginals = [ERADist("standardnormal", "PAR", nan) for _ in range(dim)]
        eranataf_dist = ERANataf(marginals, eye(dim))

        def e_fun(x):
            return -gaussian_logpdf(x)

        def sample_gen(sample_size, seed=None):
            return eranataf_dist.random(n=sample_size, seed=seed)

        sample = sample_gen(sample_size)

        super().__init__(
            lsf,
            e_fun,
            sample,
            sample_gen=sample_gen,
            prob_fail_true=prob_fail_true,
            mpp=mpp,
            eranataf_dist=eranataf_dist,
            hints=hints,
            name=name,
            vectorized=vectorized,
        )


def values_per_point(values, n: int) -> ndarray:
    """Return the values of a limit state function for `n` points with shape `(n,)`.

    Shapes like `(n,)`, `(n, 1)` or `(1,)` for a single point are fine.
    Raise a ValueError if there are not exactly `n` values.
    """
    values = asarray(values)
    if values.size != n:
        raise ValueError(
            f"The limit state function returned {values.size} values "
            f"for {n} points."
        )
    return values.reshape(n)


class Vectorizer:
    """
    A wrapper class for the limit state function.
    Dispatches calls based on arguments. Arguments can be:
        A 1-d array specifying a point in the domain of the lsf. Returns a single value: The lsf evaluation in that point.
        A 2-d arrray. Each row represents a point in the domain of the lsf. Returns a 1d array: The lsf evaluations in the rows.
        A k tuple `xi' of k-d arrays: Returns a k-d array of a meshgrid evaulation.
    """

    num_evals = 0

    def __init__(
        self, lsf: Callable, d: int, lsf_2d=None, lsf_msh=None, vectorized=False
    ) -> None:
        """Write the the callable method for dispatching based on `lsf`.
        Very slow implementation of the array and mehsgird evaluations!
        Args:
            lsf (Callable[[1-d array], float]): The limit state function with a single argument corresponding to a point evaluation
            d [int]: Dimension of `lsf`'s domain.
            lsf_2d (Callable[[2-d array], 1-d array]): The limit state function with a single argument corresponding to a 2-d array of shape `(n,d)`, returning a 1-d array of length `n` with the lsf evaluations in the points defined by the rows of the 2-d array.
            vectorized (bool): Whether `lsf` itself evaluates 2-d arrays row by row. If True, `lsf` only gets 2-d arrays: arrays of points go straight to it (unless `lsf_2d` is given) and a single point goes in as an array with one row. Otherwise `lsf` is called once per row.
        """
        if isinstance(lsf, Vectorizer):
            self.d = lsf.d
            self.lsf_1d = lsf.lsf_1d
            self.lsf_2d = lsf.lsf_2d
            self.lsf_msh = lsf.lsf_msh
            self.vectorized = lsf.vectorized
            self.num_evals = 0
        else:
            if lsf_2d is None and vectorized:
                lsf_2d = lsf
            elif lsf_2d is None:

                def lsf_2d(xx):
                    return apply_along_axis(lsf, 1, xx)

            if lsf_msh is None:

                def lsf_msh(*xi):
                    dims = xi[0].shape
                    out = zeros(dims)
                    for idx, _ in ndenumerate(out):
                        val = array([x[idx] for x in xi])
                        out[idx] = lsf(val)

            self.d = d
            self.lsf_1d = lsf
            self.lsf_2d = lsf_2d
            self.lsf_msh = lsf_msh
            self.vectorized = vectorized

    def _evaluate_rows(self, xx):
        """Evaluate the rows of `xx` and return one value per row, shape `(n,)`."""
        return values_per_point(self.lsf_2d(xx), xx.shape[0])

    def __call__(self, *args):
        """Dispatch to different versions of the limit state function.

        If args is a 1-d array of lenght `d`, return a single value: The lsf evaluation in that `d`-dimensional point.
        If args is a 2-d array of shape `(n,d)`, return a 1-d array of length `n` with the lsf evaluations in the points defined by the rows of args.
        If args is a tuple of d `d`-d arrays, return a `d`-d array. The outputs's value at the index `idx` corresponds to the `d`-dimensional point whose `k`th component is specified by `args[k][idx]`.
        """
        if len(args) == 1 and args[0].shape == (self.d,):
            # Single point evaluation
            self.num_evals = self.num_evals + 1
            if self.vectorized:
                # a vectorized lsf only gets 2-d arrays, here with one row
                return self._evaluate_rows(args[0][None, :])[0]
            return self.lsf_1d(args[0])
        if len(args) == 1 and args[0].ndim == 2 and args[0].shape[1] == self.d:
            # Evaluation of rows
            self.num_evals = self.num_evals + args[0].shape[0]
            return self._evaluate_rows(args[0])
        if len(args) == self.d and all(
            [x.ndim == self.d and x.shape == args[0].shape for x in args]
        ):
            # Meshgrid evaluation
            self.num_evals = self.num_evals + prod(args[0].shape)
            self.lsf_msh(args)
