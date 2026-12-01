import numpy as np
from numpy import random
import scipy as sp
from rareeventestimation.era.ERANataf import ERANataf
from rareeventestimation.era.ERADist import ERADist
from rareeventestimation.era.EMGM import EMGM

"""
---------------------------------------------------------------------------
Sequential importance sampling with Gaussian mixture
---------------------------------------------------------------------------
Created by:
Sebastian Geyer
Iason Papaioannou
Daniel Straub

Assistant Developers:
Matthias Willer
Peter Kaplan
Luca Sardi

Engineering Risk Analysis Group
Technische Universitat Munchen
www.bgu.tum.de/era
Contact: Antonios Kamariotis (antonis.kamariotis@tum.de)
---------------------------------------------------------------------------
Version 2021-03
* input dimensions of limit state function changed to rows*columns =
  samples*dimensions (adaptation to new ERANataf class)
---------------------------------------------------------------------------
Comments:
* The SIS method in combination with a Gaussian Mixture model can only be
  applied for low-dimensional problems, since its accuracy decreases
  dramatically in high dimensions.
---------------------------------------------------------------------------
Input:
* N      : Number of samples per level
* p      : N/number of chains per level
* g_fun  : limit state function
* distr  : Nataf distribution object or
              marginal distribution object of the input variables
* k_init : initial number of Gaussians in the mixture model
* burn   : burn-in period
* tarCoV : target coefficient of variation of the weights
*transform_lsf: bool, whether to transform g_fun into standard space
---------------------------------------------------------------------------
Output:
* Pr       : probability of failure
* num_levels        : total number of levels
* samplesU : object with the samples in the standard normal space
* samplesX : object with the samples in the original space
* k_fin    : final number of Gaussians in the mixture
* COV_Sl   : final coefficient of variation of weights
---------------------------------------------------------------------------
Based on:
1. "Sequential importance sampling for structural reliability analysis"
   Papaioannou et al.
   Structural Safety 62 (2016) 66-75
---------------------------------------------------------------------------
"""


def SIS_GM(
    N,
    p,
    g_fun,
    distr,
    k_init,
    burn,
    tarCoV,
    seed=None,
    initial_sample=None,
    verbose=False,
    transform_lsf=True,
):
    if seed is not None:
        random.seed(seed=seed)
    if (N * p != np.trunc(N * p)) or (1 / p != np.trunc(1 / p)):
        raise RuntimeError(
            "N*p and 1/p must be positive integers. Adjust N and p accordingly"
        )

    # initial check if there exists a Nataf object
    if isinstance(distr, ERANataf):  # use Nataf transform (dependence)
        dim = len(distr.Marginals)  # number of random variables (dimension)

        def u2x(u):
            return distr.U2X(u)  # from u to x

    elif isinstance(
        distr[0], ERADist
    ):  # use distribution information for the transformation (independence)
        # Here we are assuming that all the parameters have the same distribution !!!
        # Adjust accordingly otherwise or create an ERANataf object
        dim = len(distr)  # number of random variables (dimension)

        def u2x(u):
            return distr[0].icdf(sp.stats.norm.cdf(u))  # from u to x

    else:
        raise RuntimeError(
            "Incorrect distribution. Please create an ERADist/Nataf object!"
        )

    # LSF in standard space
    if transform_lsf:

        def g(u):
            return g_fun(np.array(u2x(u), ndmin=2))

    else:

        def g(u):
            return g_fun(np.array(u, ndmin=2))

    # Initialization of variables and storage
    max_it = 100  # estimated number of iterations
    m = 0  # counter for number of levels
    samplesU = []  # space for samples in U-space

    # Properties of SIS
    nsamlev = N  # number of samples
    nchain = int(nsamlev * p)  # number Markov chains
    lenchain = int(nsamlev / nchain)  # number of samples per Markov chain

    # initialize samples
    accrate = np.zeros([max_it])  # space for acceptance rate
    Sk = np.ones([max_it])  # space for expected weights
    sigmak = np.zeros([max_it])  # space for sigmak

    # Step 1
    # Perform the first Monte Carlo simulation
    if initial_sample is None:
        uk = sp.stats.norm.rvs(size=(nsamlev, dim))  # initial samples
    else:
        uk = initial_sample
    gk = g(uk)  # evaluations of g

    # save samples
    samplesU.append(uk)

    # set initial subset and failure level
    gmu = np.mean(gk)

    # Iteration
    for m in range(max_it):
        # Step 2 and 3
        # compute sigma and weights
        if m == 0:

            def func(x):
                return abs(
                    np.std(sp.stats.norm.cdf(-gk / x))
                    / np.mean(sp.stats.norm.cdf(-gk / x))
                    - tarCoV
                )

            sigma2 = sp.optimize.fminbound(func, 0, 10.0 * gmu)
            sigmak[m + 1] = sigma2
            wk = sp.stats.norm.cdf(-gk / sigmak[m + 1])
        else:

            def func(x):
                return abs(
                    np.std(
                        sp.stats.norm.cdf(-gk / x) / sp.stats.norm.cdf(-gk / sigmak[m])
                    )
                    / np.mean(
                        sp.stats.norm.cdf(-gk / x) / sp.stats.norm.cdf(-gk / sigmak[m])
                    )
                    - tarCoV
                )

            sigma2 = sp.optimize.fminbound(func, 0, sigmak[m])
            sigmak[m + 1] = sigma2
            wk = sp.stats.norm.cdf(-gk / sigmak[m + 1]) / sp.stats.norm.cdf(
                -gk / sigmak[m]
            )

        # Step 4
        # compute estimate of expected w
        Sk[m] = np.mean(wk)
        # Exit algorithm if no convergence is achieved
        if Sk[m] == 0:
            break
        wnork = wk / Sk[m] / nsamlev  # compute normalized weights

        # fit Gaussian Mixture
        [mu, si, ww] = EMGM(uk.T, wnork.T, k_init)

        # Step 5: resample
        # seeds for chains
        ind = np.random.choice(range(nsamlev), nchain, True, wnork)
        gk0 = gk[ind]
        uk0 = uk[ind, :]

        # Step 6: perform MH
        # Draw the random numbers of all chains first, in the order in which
        # running one chain after the other draws them. The candidates do not
        # depend on the state of the chain (independence sampler).
        nstep = lenchain + burn
        ucands = np.zeros([nchain, nstep, dim])
        uhelps = np.zeros([nchain, nstep])
        for k in range(nchain):
            for i in range(nstep):
                # get candidate sample from conditional normal distribution
                indw = np.random.choice(np.arange(len(ww)), 1, True, ww)[0]
                ucands[k, i, :] = sp.stats.multivariate_normal.rvs(
                    mean=mu[:, indw], cov=si[:, :, indw]
                )
                uhelps[k, i] = sp.stats.uniform.rvs()

        # Advance all chains together: one call of g per step for all chains.
        alphak = np.zeros([nchain])  # initialize chain acceptance rate
        gk = np.zeros([nsamlev])  # delete previous samples
        uk = np.zeros([nsamlev, dim])  # delete previous samples
        u0 = uk0.copy()  # current state of every chain
        g0 = np.reshape(gk0, nchain)
        for i in range(nstep):
            ucand = ucands[:, i, :]

            # Evaluate limit-state function
            gcand = np.reshape(g(ucand), nchain)

            # compute acceptance probability
            pdfn = 0
            pdfd = 0
            for ii in range(len(ww)):
                pdfn = pdfn + ww[ii] * sp.stats.multivariate_normal.pdf(
                    u0, mu[:, ii], si[:, :, ii]
                )
                pdfd = pdfd + ww[ii] * sp.stats.multivariate_normal.pdf(
                    ucand, mu[:, ii], si[:, :, ii]
                )

            alpha = np.minimum(
                1,
                sp.stats.norm.cdf(-gcand / sigmak[m + 1])
                * np.prod(sp.stats.norm.pdf(ucand), axis=1)
                * pdfn
                / sp.stats.norm.cdf(-g0 / sigmak[m + 1])
                / np.prod(sp.stats.norm.pdf(u0), axis=1)
                / pdfd,
            )
            alphak = alphak + alpha / nstep

            # check if sample is accepted
            accept = uhelps[:, i] <= alpha
            u0 = np.where(accept[:, None], ucand, u0)
            g0 = np.where(accept, gcand, g0)

            # chain k keeps its samples after the burn-in in rows
            # k*lenchain to (k+1)*lenchain - 1
            if i >= burn:
                rows = np.arange(nchain) * lenchain + (i - burn)
                uk[rows, :] = u0
                gk[rows] = g0

        uk = uk[:nsamlev, :]
        gk = gk[:nsamlev]

        # save samples
        samplesU.append(uk)

        # compute mean acceptance rate of all chains in level m
        accrate[m] = np.mean(alphak)

        if sigmak[m + 1] == 0:
            COV_Sl = np.nan
        else:
            COV_Sl = np.std(
                (gk < 0) / sp.stats.norm.cdf(-gk / sigmak[m + 1])
            ) / np.mean((gk < 0) / sp.stats.norm.cdf(-gk / sigmak[m + 1]))
        if verbose:
            print("\nCOV_Sl =", COV_Sl)
            print("\t*MH-GM accrate =", accrate[m])
        if COV_Sl < tarCoV:
            break

    # needed steps
    k_fin = len(ww)
    num_levels = m + 1

    # Calculation of the Probability of failure
    # accfin = accrate[m]
    const = np.prod(Sk)
    tmp1 = gk < 0
    tmp2 = -gk / sigmak[m + 1]
    tmp3 = sp.stats.norm.cdf(tmp2)
    tmp4 = tmp1 / tmp3
    Pr = np.mean(tmp4) * const
    # Pr    = np.mean((gk < 0)/sp.stats.norm.cdf(-gk/sigmak[m]))*const

    # transform the samples to the physical/original space
    samplesX = list()
    for i in range(num_levels):
        samplesX.append(u2x(samplesU[i][:, :]))

    return Pr, num_levels, samplesU, samplesX, k_fin, COV_Sl
