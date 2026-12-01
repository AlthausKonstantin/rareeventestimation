# Changelog

## v0.4.0 (01/12/2026)
- works with numpy 1.26 and numpy 2, tested with python 3.11 and 3.14. Python 3.8 and 3.9 are dropped.
- replaced everything that was removed or deprecated: `distutils`, `np.infty`, `np.int`, `np.fix`, `numpy.matlib`.
- SIS and EnKF solver return a solution with the error message if the limit state function fails.
- high dimensional CBREE test uses the median over several seeds.
- update packages and github actions.
- `Problem` and `NormalProblem` take `vectorized=True` for a limit state function that evaluates arrays of points. SIS then evaluates batches instead of single points.
- SIS advances its Markov chains together, with one call of the limit state function per step (aCS: per step and group of chains). The random numbers are drawn in the same order as in the old chain-by-chain loop, so the estimates for a given seed do not change.
- EnKF evaluates the final importance sample in one call and no longer evaluates the limit state function at the ensemble mean in every step.
- SIS and EnKF work with a limit state function that returns shape `(1,)` for a point or `(n, 1)` for `n` points.
- SIS and EnKF with `mixture_model="vMFNM"` are reproducible with a seed. In v0.3.0 the vMFNM sampler ignored the seed.
- the EnKF tests run both mixture models.
- CMC checks that the limit state function returns one value per point. It accepts shape `(n, 1)`, and it returns `nan` with the error message instead of an estimate if no batch could be evaluated.
- CMC stops at the first batch in which the limit state function fails, instead of trying every batch again.
- `SIS` and `ENKF` raise a `TypeError` for a keyword argument they do not know, instead of ignoring it. Their keywords and defaults are unchanged.
- The built-in problems (toy problems, nonlinear oscillator, diffusion and flow-rate problem) set `vectorized=True`, so SIS evaluates the toy problems and the oscillator in batches.

## v0.3.0
- new interface of CBREE solver for constant stepsize
- update packages
- added new notebooks with figures for forthcoming paper.

## v0.2.0
- upgraded python and package to latest version.
- added ci/cd pipeline.
- added new notebooks with figures for forthcoming paper.
- reorganized project.

## v0.1.3
- security update in dependencies: https://github.com/advisories/GHSA-9jmq-rx5f-8jwq

## v0.1.2 (05/07/2022)

- added web-links to `pyproject.toml`.

## v0.1.1 (18/07/2022)

- figures for thesis can now made using jupyter notebooks.
- precomputed data is automatically loaded.

## v0.1.0 (16/05/2022)
- First release of `rareeventestimation`!
