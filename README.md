# NumFoil: A Repository on Thin Airfoil Theory

[![Python 3.8][python_badge]](https://www.python.org/downloads/release/python-382/)
[![License: Apache 2.0][apache_badge]](https://www.apache.org/licenses/LICENSE-2.0)
[![Code Style: Black][black_badge]](https://github.com/ambv/black)
[![CICD: GitHub Actions][build_status]](https://github.com/skilkis/numfoil/actions)
[![Code Coverage][codecov_badge]](https://codecov.io/gh/skilkis/numfoil)

## Installation

Once [Git] is installed on the system the following command will install
NumFoil:

``` cmd
pip install  git+https://github.com/skilkis/numfoil.git
```

## Documentation

- [Airfoil repair and normalization](docs/airfoil_repair.md): how coordinate files
  (e.g. UIUC) are cleaned and normalized, with every repair case and examples.
- [Parameterizations](docs/parameterizations_demo.ipynb): the preprocessing step by
  step, how to use the B-spline, CST, Kulfan, Bezier and PARSEC airfoils, and their
  fitting error on all UIUC airfoils.
- [Bezier fit](docs/bezier_fit_demo.ipynb): damping and free control-point x of the
  Bezier fit, compared with plain least squares and the former SLSQP fit.
- [Thickness repair](docs/thickness_repair_demo.ipynb): the negative-thickness repair
  of the Kulfan fit, old and current approaches compared.
- `numfoil.torch`: batched, differentiable PyTorch versions of every parameterization,
  with the same class and method names as `numfoil.geometry` (conventions in the
  docstring of `numfoil/torch/curve.py`; NumPy parity in
  `tests/test_numfoil/test_torch/test_parity.py`).

<!-- Un-wrapped URL's below (Mostly for Badges) -->
[python_badge]: https://img.shields.io/badge/python-3.8-blue.svg
[apache_badge]: https://img.shields.io/badge/license-Apache%202.0-brightgreen.svg
[black_badge]: https://img.shields.io/badge/code%20style-black-000000.svg
[build_status]: https://github.com/skilkis/numfoil/workflows/build/badge.svg
[codecov_badge]: https://codecov.io/gh/skilkis/numfoil/branch/master/graph/badge.svg
[Git]: https://git-scm.com/
