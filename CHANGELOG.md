# Changelog

## v0.4.0
- works with numpy 1.26 and numpy 2, tested with python 3.11 and 3.14. Python 3.8 and 3.9 are dropped.
- replaced everything that was removed or deprecated: `distutils`, `np.infty`, `np.int`, `np.fix`, `numpy.matlib`.
- SIS and EnKF solver return a solution with the error message if the limit state function fails.
- high dimensional CBREE test uses the median over several seeds.
- update packages and github actions.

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
