# PyDebye

Tool to compute the Debye-Scherrer line profile for LAMMPS dump and restart files, written in 100% Python. Supports periodic boundary conditions for orthogonal simulation cells using the minimum image convention. 

## Getting Started

git clone https://github.com/mb4512/PyDebye.git

### Prerequisites

The installable package supports Python 3.11–3.13. The original scripts were written with Python 3.8.2.

Required libraries:
```
numpy
scipy
numba
```

MPI (`mpi4py`) and FFTW (`mpi4py-fft` plus native FFTW) are optional; see installation below.

### Installing

It is highly recommended to run this on a [virtual environment](https://docs.python.org/3/tutorial/venv.html) for python. All required libraries are easily installed with 
```
pip install numpy
pip install etc...
```

For parallel use in an HPC environment, ensure to first module load the MPI version which will be used in the parallel jobs, and only then install mpi4py, as otherwise mpi4py will be linked to the incorrect MPI version.

Note that on some systems, pip fails to install `numba` because of a missing `llvm` dependecy. In some cases, this can be fixed by running:
```
pip install llvmlite==0.31.0
```
with an up to date `pip` and `setuptools`.


## Running the code 

The scripts support serial mode and parallel MPI mode. Parallel mode comes highly recommended for systems larger than 100,000 atoms. For example, computing the spectrum for 100,000 atoms with no periodic boundary conditions takes about 1 minute on a single thread. The computational time scales as O(N^2) with the number of atoms N if no cutoff is used, and scales as O(N) if a cutoff is used. In periodic systems, the cutoff cannot be larger than half the smaller box length.

For an overview of input parameters and default values, run
```
python debyescherrer.py -h
```

or 

```
python debyescherrer.py --help
```

For an example of serial usage, the below command will build the bond histogram for the given LAMMPS data file `lammpsfiles/vacanneal_slow_9_1800.relax` using 3D PBC with a cutoff radius of 30 Angstroms, and then compute the Debye-Scherrer spectrum with applied continuum correction and damping window function:
```
python3 debyescherrer.py lammpsfiles/vacanneal_slow_9_1800.relax -ft data -pbc -rc 30.0 -damp -ccor
```
This will take around 40 seconds. 

The same command can be run in parallel MPI mode using
```
mpirun -n X python3 debyescherrer.py lammpsfiles/vacanneal_slow_9_1800.relax -ft data -pbc -rc 30.0 -damp -ccor
```
where `X` is the number of MPI threads. For 8 threads, this will take around 5 seconds.

By default, histogram and spectrum files are saved in `histogram.dat` and `spectrum.dat`, respectively. Output files can be changed with the `-hx` and `-sx` flags. In the histogram file, the first column is the bin mid-point and the second column is the number of atoms in the bin.  In the spectrum file, the first column is the s value and the second column is the scattering intensity.

Once a histogram is stored, it can be used as input to quickly recompute the spectrum, here for example with a higher resolution in reciprocal space:
```
mpirun -n X python3 debyescherrer.py histogram.dat -ft hist -damp -ccor -spts 1001
```


## Tests

Run `python -m pytest -v -ra` for the small CPU tests. See
[tests/README.md](tests/README.md) for dependencies, analytical expectations, and
the optional one/four-rank SciPy and FFTW reference regressions.

## To be implemented

Currently only completely free boundaries or 3D periodic boundaries are supported, mixed boundaries are to be implemented. N*log(N) scaling Structurefactor methods was implemented, but requires documentation,

## Authors

* **Max Boleininger**, [UKAEA](http://www.ccfe.ac.uk/), max.boleininger@ukaea.uk
* **Andrew Warwick**, [UKAEA](http://www.ccfe.ac.uk/) , andrew.warwick@ukaea.uk


## Installing the package

Python 3.11–3.13 is supported. This bounded range matches the CI matrix and
Numba-compatible interpreter generations; newer Python versions should be added
only after the numerical and wheel-install checks pass. Serial use needs NumPy,
SciPy and Numba; MPI and FFTW are optional.

```sh
python -m pip install .
pydebye --help
pydebye lammpsfiles/vacanneal_slow_9_1800.relax -ft data -m fft -fm SCIPY
# For parallel FFTW, first install your system's MPI and FFTW development libraries:
python -m pip install '.[fftw]'
mpirun -n 4 pydebye lammpsfiles/vacanneal_slow_9_1800.relax -ft data -m fft -fm FFTW
```

Use `.[mpi]` for MPI with SciPy only. The source-checkout command
`python debyescherrer.py ...` remains supported. The wheel installs the
namespaced `pydebye` package, not a top-level `lib` package; setuptools maps the
existing source directory to that installed namespace.

## Local package verification

```sh
python -m pip install build twine
python -m build
python -m twine check dist/*
python -m venv /tmp/pydebye-installed
/tmp/pydebye-installed/bin/python -m pip install dist/*.whl
cp tests/pyscripts/installed_smoke.py /tmp/pydebye-installed-smoke.py
(cd /tmp && PATH="/tmp/pydebye-installed/bin:$PATH" python pydebye-installed-smoke.py)
python -m pip install '.[test]'
python -m pytest -v -ra
# With MPI, FFTW and the fftw extra installed:
MPIEXEC_FLAGS=--oversubscribe python -m pytest --run-integration -v -ra
```

The installed smoke test checks `--help`, successful process exit, output shape,
finite values, reciprocal coordinates and an analytical one-atom spectrum.
Pull-request CI builds both distributions on every supported Python version,
installs each wheel into a fresh environment, and runs this check outside the
checkout. A separate Linux job runs all MPI/FFTW reference cases. Ruff runs if
Ruff configuration is added; this checkout currently has no Ruff configuration.

## Releases

Set `project.version` in `pyproject.toml`, run the checks above, commit the
release changes and, when ready to publish a GitHub Release, run:

```sh
git tag v0.3.0  # replace with the version in pyproject.toml
git push origin v0.3.0
```

The release workflow rejects mismatched tags, builds and checks distributions,
smoke-tests the wheel and verifies that the source archive can build a wheel.
It attaches the exact verified distributions to the GitHub Release, without
rebuilding them in the release job.

PyPI publishing is disabled by default. To opt in, configure a PyPI Trusted
Publisher for the intended PyPI project using owner `mb4512`, repository
`PyDebye`, workflow filename `release.yml`, and environment `pypi`. Create that
GitHub environment (preferably with required reviewers), then set the GitHub
repository Actions variable `PYPI_PUBLISH` to `true`. Confirm that the PyPI
project name is available or controlled by the maintainers before enabling it.
The publishing job uses OIDC (`id-token: write`), requires no stored API token,
and uploads the same verified artifacts. Leave the variable unset to publish
only a GitHub Release.
