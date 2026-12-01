# CuPy backend verification

## Contract and implementation

`-m fft -fm CUPY` selects a single CUDA device and one MPI rank. No CuPy import
occurs on the CPU path. The production implementation is `lib/cupy_backend.py`;
the branch in `StructureFactor.SOAS_build_structurefactor_fftw` occurs after
shared shape/basis/resolution/Sobol construction and before distributed CPU
array allocation.

Deposition uses the existing CPU coordinate conversion and trilinearly
interpolated Gaussian kernel exactly, once per calculation. Its modulo wrapping
and existing coordinate conventions are unchanged. This is a hybrid backend:
initial density construction is on the CPU. The base density, modulated fields,
FFT amplitudes, reciprocal coordinates, intensities, bins and accumulated shell
sums/counts remain device arrays during sampling. Host transfers are initial
setup, small shell reductions and selected export rows. The CuPy FFT is complex128
with unnormalized forward transforms (`norm='backward'`), and uses the CPU's
positive modulation phase and reciprocal shift. Gaussian smoothing correction
and automatic sparse threshold selection use the existing CPU methods.

CUDA shell geometry explicitly evaluates `fma(x,x,y*y) + z*z`, the correctly
rounded square root, then multiplication by a reciprocal computed once per
width. `--fmad=false` prevents implicit contraction; no fast-math flag is used.
The explicit CUDA FMA intrinsic remains fused. The boundary check calls this
same production kernel at all eight signs of families 17, 25, 34 and 50 on the
reference grid, expecting bins 51, 74, 102 and 149. Rounding intentionally goes
both above and below the mathematical boundaries. No epsilon is added.

Sparse exports retain raw (uncorrected) intensities, sample/C-order traversal,
the existing coordinate/intensity columns, header, filename and precision.
Both negative thresholds retaining zeros and automatic sparse selection are
checked against the CPU. The final occupied spectrum bin remains omitted,
as documented separately in [OUTPUT_COMPATIBILITY.md](OUTPUT_COMPATIBILITY.md).
The four reference files and their checks are unchanged.

## Standalone and pytest checks

`python tests/pyscripts/gpu_parity.py` runs eight CLI comparisons in fresh
directories/processes: perfect BCC and deterministically perturbed BCC, zero or
four Sobol shifts, retaining all in-range diffraction points or automatic sparse
selection. The small grid is 32 cubed, with 128 atoms and atoms on/near periodic
faces. The driver seeds the CLI's atom shuffle identically for both backends;
it does not alter CLI behavior. Every child exit code and expected output is
checked. The same comparison functions run under pytest's `gpu` marker.

Assertions are separated by quantity:

- Spectrum layout, increasing grid and finite values; grid tolerance `rtol=0`,
  `atol=1e-14`; integer shell counts must match exactly.
- Full-precision shell intensities: `rtol=1e-10`, `atol=1e-12`, unchanged from
  existing CPU reference tests.
- Sparse row count/order and all vector coordinates (`rtol=0`, `atol=1e-9`).
  Exported intensities use `rtol=1e-8`, `atol=1e-12`, reflecting the existing
  nine-significant-digit text format. An approximately one-unit-last-digit
  decimal printing difference can exceed the full-precision tolerance.
- Reports include maximum absolute differences, relative differences with an
  `atol` denominator floor, and absolute differences for weak intensities
  (at most 1e-8 of the maximum), including zeros. Relative errors at zeros alone
  are not meaningful; their absolute tolerance remains 1e-12.

These are **provisional GPU acceptance tolerances**, not empirically established
GPU error bounds. There are no observed GPU differences on this host. They must
be assessed on real hardware before claiming numerical parity; do not widen
bounds or regenerate fixtures merely to obtain a pass. FFT/reduction order,
GPU trigonometric functions and decimal export rounding may differ. Automatic
threshold or radial-boundary selection can also be sensitive to last-bit
rounding; a row-selection difference fails the parity check.

The standalone script fails if CUDA is requested but unavailable. `--cpu-only`
runs all eight CPU calculations without importing CuPy. Pytest instead skips
only GPU tests when its separate CuPy/device probe fails; once that probe
succeeds, compilation, execution and comparison errors fail the test.
CPU-only pytest coverage includes four SciPy calculations with CuPy and MPI
imports blocked, unavailable-CuPy CLI output, multi-rank rejection, and simulated
no-device/OOM error paths. The existing independent real-space/BCC tests remain.

## Timing and memory

`python tests/pyscripts/gpu_parity.py --benchmark` prints platform, Python,
NumPy, SciPy, Numba, CuPy/CUDA configuration and `nvidia-smi` hardware/driver
information. It times fresh CLI processes including input reading, host
voxelization, JIT/FFT setup, computation and spectrum/diffraction output, with
identical inputs/settings and one CPU numerical-library thread. GPU completion
is synchronized before exit. These are small cold-process verification cases,
not a throughput claim for production snapshots; cache state can affect timings.

With `--benchmark`, process GPU memory is sampled using `nvidia-smi` roughly
every 100 ms (plus query time). The reported maximum includes device allocations
outside CuPy's memory pool, such as context/workspace allocations. It is a
**sampled lower bound on peak GPU memory**, not a guaranteed instantaneous peak;
short allocations may be missed. Null means no usable sample, not zero usage.
Monitoring adds overhead to GPU timing; run without `--benchmark` for timings
without that overhead. Use a CUDA profiler for exact allocation-lifetime peaks
and repeat representative production workloads before claiming a speed-up.

## Actually verified: 2026-11-27

Host: Apple arm64, macOS 26.5 / Darwin 25.5.0; Python 3.12.0, NumPy 2.5.5,
SciPy 1.18.1, Numba 0.68.1, pytest 9.2.0. No NVIDIA GPU, `nvidia-smi` or CuPy
is available. No GPU elapsed time, GPU memory measurement or speed-up exists.

- Default pytest: **12 passed, 13 skipped, 0 failed** (27.98 seconds).
  Skips: eight GPU CLI comparisons, one GPU boundary test, four opt-in MPI
  reference cases.
- Standalone `--cpu-only`: **all eight cases passed**. Whole-process CPU
  times ranged from 3.72 to 4.05 seconds in this run; these are validation timings,
  not CPU/GPU benchmark results.
- Full `pytest --run-integration -v -ra`: **14 passed, 11 skipped, 0 failed**
  (36.85 seconds). Both SciPy reference cases (one/four MPI ranks) passed;
  both FFTW cases skipped because `mpi4py_fft` is absent. The other nine skips
  are GPU cases. An initial sandboxed run had two MPI launch failures
  (`bind: Operation not permitted`); the successful rerun allowed local sockets.

Pending hardware verification: CUDA kernel compilation, all eight numerical
parity/export comparisons (including weak intensities and auto thresholds), all
32 reference-boundary assignments, actual device OOM behavior, cuFFT execution,
whole-calculation GPU timings and peak GPU memory. No other GPU architecture
has been tested. The simulated error-path tests do not verify real CUDA errors.
