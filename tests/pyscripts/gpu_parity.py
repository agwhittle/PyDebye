"""Standalone CLI parity check; pytest imports the same cases and assertions.

No pytest dependency. Each backend runs in a fresh directory/process. Use
--cpu-only on hosts without CUDA; GPU comparisons are never silently omitted.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RTOL, ATOL = 1e-10, 1e-12


def cuda_probe():
    return subprocess.run(
        [sys.executable, "-c", "from lib.cupy_backend import require_cuda; "
         "cp = require_cuda(); print(cp.__version__); cp.show_config()"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def write_crystal(directory, perturbed):
    a, cells = 3.1652, 4
    origins = np.array(list(itertools.product(range(cells), repeat=3)), dtype=float)
    xyz = a * np.concatenate((origins, origins + 0.5))
    if perturbed:
        xyz += np.random.default_rng(741).normal(0, 0.07, xyz.shape)
        xyz %= cells * a
    # Atoms at/near the faces exercise the shared deposition's periodic wrap.
    path = directory / "atoms.dump"
    with path.open("w") as stream:
        stream.write(f"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(xyz)}\n"
                     + "ITEM: BOX BOUNDS pp pp pp\n" + f"0 {cells*a}\n" * 3
                     + "ITEM: ATOMS id type x y z\n")
        for index, point in enumerate(xyz, 1):
            stream.write(f"{index} 1 " + " ".join(f"{x:.17g}" for x in point) + "\n")
    return path


def run_backend(directory, source, backend, shifts, threshold=-1, env=None, benchmark=False):
    directory.mkdir()
    # Seed the legacy CLI's atom shuffle identically, without changing the CLI.
    driver = ("import runpy, sys, numpy as np; np.random.seed(291); "
              "sys.path.insert(0, sys.argv[1]); "
              "sys.argv = sys.argv[1:]; sys.argv[0] += '/debyescherrer.py'; "
              "runpy.run_path(sys.argv[0], run_name='__main__')")
    command = [sys.executable, "-c", driver, str(ROOT), str(source),
               "-m", "fft", "-fm", backend, "-dx", str(3.1652 / 7.75),
               "-ns", str(shifts), "-ediff", "spots", "-ekmin", "0.013",
               "-ekmax", "0.593", "-ith", str(threshold), "-sx", "spectrum.dat"]
    environment = dict(os.environ if env is None else env)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[name] = "1"
    # Process-specific nvidia-smi samples include cuFFT workspaces and the CUDA
    # context, unlike CuPy's allocator counters. This is a sampled lower bound
    # on peak usage; short-lived allocations between samples can be missed.
    memory_samples = []
    start = time.perf_counter()
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        process = subprocess.Popen(command, cwd=directory, env=environment, stdout=out, stderr=err)
        try:
            while process.poll() is None:
                if benchmark and backend == "CUPY":
                    report = subprocess.run(
                        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10, check=True,
                    )
                    for line in report.stdout.splitlines():
                        pid, memory = [x.strip() for x in line.split(",")]
                        if pid == str(process.pid) and memory.isdigit():
                            memory_samples.append(int(memory))
                if time.perf_counter() - start > 180:
                    raise TimeoutError(f"{backend} calculation exceeded 180 seconds")
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    elapsed = time.perf_counter() - start
    assert process.returncode == 0, ((directory / "stdout.log").read_text()
                                     + (directory / "stderr.log").read_text())
    spectrum = np.loadtxt(directory / "spectrum.dat", ndmin=2)
    path = directory / "spots.0.xyz"
    spots = np.loadtxt(path, skiprows=2, ndmin=2)
    assert spectrum.shape[1] == 3 and spots.shape[1] == 4
    assert np.isfinite(spectrum).all() and np.isfinite(spots).all()
    assert np.all(np.diff(spectrum[:, 0]) > 0)
    assert np.all(spectrum[:, 2] >= 0)
    np.testing.assert_array_equal(spectrum[:, 2], np.rint(spectrum[:, 2]))
    assert int(path.read_text().splitlines()[0]) == len(spots)
    assert path.read_text().splitlines()[1] == "# kx ky kz intensity"
    assert len(spots) > 0
    metrics = {"backend": backend, "elapsed_seconds": elapsed,
               "sampled_peak_process_gpu_MiB": max(memory_samples) if memory_samples else None,
               "gpu_memory_samples": len(memory_samples)}
    return spectrum, spots, metrics


def compare(cpu, gpu):
    spectrum, spots, _ = cpu
    actual, exported, _ = gpu
    assert spectrum.shape == actual.shape
    np.testing.assert_allclose(actual[:, 0], spectrum[:, 0], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual[:, 2], spectrum[:, 2])
    np.testing.assert_allclose(actual[:, 1], spectrum[:, 1], rtol=RTOL, atol=ATOL)
    assert spots.shape == exported.shape, "export selection or row count differs"
    # Compare every coordinate in traversal/sample order, not just a powder sum.
    np.testing.assert_allclose(exported[:, :3], spots[:, :3], rtol=0, atol=1e-9)
    # The export prints nine significant digits; one decimal rounding step is
    # larger than the full-precision spectrum's tolerance.
    np.testing.assert_allclose(exported[:, 3], spots[:, 3], rtol=1e-8, atol=ATOL)
    metrics = {}
    for name, reference, calculated in (("spectrum", spectrum[:, 1], actual[:, 1]),
                                         ("export", spots[:, 3], exported[:, 3])):
        diff = np.abs(calculated - reference)
        weak = np.abs(reference) <= np.max(np.abs(reference)) * 1e-8
        metrics[name] = {"max_absolute_difference": float(diff.max()),
                         "max_relative_difference_above_atol": float(
                             np.max(diff / np.maximum(np.abs(reference), ATOL))),
                         "weak_count": int(weak.sum()),
                         "weak_max_absolute_difference": float(diff[weak].max()) if weak.any() else 0.0}
    return metrics


def verify_boundaries():
    sys.path.insert(0, str(ROOT))
    from lib.cupy_backend import require_cuda, shell_geometry
    from lib.readfile import ReadFile
    from lib.structurefactor import StructureFactor

    cp = require_cuda()
    atoms = ReadFile(ROOT / "lammpsfiles/vacanneal_slow_9_1800.relax")
    atoms.load()
    shape = np.array([128, 128, 126])
    model = StructureFactor(atoms)
    model.construct_basis_sets(atoms.cmat, shape)
    width = 2 * np.loadtxt(ROOT / "tests/reference_output/svm_scipy_single.dat")[0, 0]
    n = int(np.prod(shape))
    bins = cp.empty(n, dtype=cp.int64)
    vectors = cp.empty((n, 3), dtype=cp.float64)
    radius2 = cp.empty(n, dtype=cp.float64)
    shell_geometry(cp)(((n + 255)//256,), (256,),
                       (np.int64(n), np.int64(shape[1]), np.int64(shape[2]), np.int64(shape[0]),
                        cp.asarray(model.bmat, order="C"), cp.zeros(3), np.float64(1.0/width),
                        bins, vectors, radius2))
    # Reference rounding deliberately goes both ways: 17 and 34 round up to
    # mathematical integer boundaries; 25 and 50 round just below them.
    for index, expected in ((17, 51), (25, 74), (34, 102), (50, 149)):
        for signs in itertools.product((-1, 1), repeat=3):
            offset = index * np.array(signs) % shape
            linear = np.ravel_multi_index(tuple(offset), shape)
            assert int(bins[linear].get()) == expected, (index, signs, expected)
    print("PASS: 32 GPU reference-boundary assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="sample nvidia-smi process memory; adds monitoring overhead")
    args = parser.parse_args()
    if args.boundary_only:
        verify_boundaries()
        return
    print(json.dumps({"platform": platform.platform(), "processor": platform.processor(),
                      "python": sys.version, "numpy": np.__version__}))
    if not args.cpu_only:
        probe = cuda_probe()
        if probe.returncode:
            parser.exit(2, probe.stderr)
        print(probe.stdout)
        if args.benchmark:
            subprocess.run(["nvidia-smi"], check=True)
    import scipy
    import numba
    print(json.dumps({"scipy": scipy.__version__, "numba": numba.__version__}))
    with tempfile.TemporaryDirectory(prefix="pydebye-parity-") as temporary:
        root = Path(temporary)
        for perturbed, shifts, threshold in itertools.product((False, True), (0, 4), (-1, 0)):
            case = root / f"perturbed-{perturbed}-shifts-{shifts}-threshold-{threshold}"
            case.mkdir()
            source = write_crystal(case, perturbed)
            cpu = run_backend(case / "cpu", source, "SCIPY", shifts, threshold)
            report = {"case": case.name, "cpu": cpu[2]}
            if not args.cpu_only:
                gpu = run_backend(case / "gpu", source, "CUPY", shifts, threshold, benchmark=args.benchmark)
                report.update(gpu=gpu[2], differences=compare(cpu, gpu))
            print(json.dumps(report), flush=True)
    print("PASS: 8 CPU cases" if args.cpu_only else "PASS: 8 CPU/GPU comparisons")


if __name__ == "__main__":
    main()
