"""CPU-only failure paths and optional real-device parity; no mocked GPU numerics."""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyscripts.gpu_parity import ROOT, compare, cuda_probe, run_backend, write_crystal


@pytest.fixture(scope="module")
def cuda_available():
    result = cuda_probe()
    if result.returncode:
        pytest.skip("NVIDIA CUDA/CuPy unavailable: " + result.stderr.strip().splitlines()[-1])


@pytest.mark.parametrize("perturbed", [False, True], ids=["crystal", "snapshot"])
@pytest.mark.parametrize("shifts", [0, 4], ids=["unshifted", "shifted"])
def test_cpu_fft_without_cupy(tmp_path, serial_env, perturbed, shifts):
    source = write_crystal(tmp_path, perturbed)
    run_backend(tmp_path / "cpu", source, "SCIPY", shifts, env=serial_env)


@pytest.mark.gpu
@pytest.mark.parametrize("perturbed", [False, True], ids=["crystal", "snapshot"])
@pytest.mark.parametrize("shifts", [0, 4], ids=["unshifted", "shifted"])
@pytest.mark.parametrize("threshold", [-1, 0], ids=["all-points", "automatic-sparse"])
def test_gpu_cli_parity(cuda_available, tmp_path, cli_env, perturbed, shifts, threshold):
    source = write_crystal(tmp_path, perturbed)
    cpu = run_backend(tmp_path / "cpu", source, "SCIPY", shifts, threshold, env=cli_env)
    gpu = run_backend(tmp_path / "gpu", source, "CUPY", shifts, threshold, env=cli_env)
    print(compare(cpu, gpu))


def test_unavailable_cupy_cli(write_dump, run_cli, serial_env):
    source = write_dump([(1, 1, 1)])
    directory, result = run_cli([source, "-m", "fft", "-fm", "CUPY", "-ns", "0"],
                                env=serial_env, expected_code=2)
    assert "CUPY" in result.stderr and "Install" in result.stderr
    assert "CUDA" in result.stderr and "-fm SCIPY" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (directory / "spectrum.dat").exists()


def test_gpu_rejects_multiple_ranks_before_loading_cupy():
    from lib.cupy_backend import require_cuda
    with pytest.raises(RuntimeError, match="one MPI rank"):
        require_cuda(4)


def test_no_cuda_device(monkeypatch):
    from lib.cupy_backend import require_cuda
    fake = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 0)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    with pytest.raises(RuntimeError, match="driver, device visibility"):
        require_cuda()


def test_gpu_out_of_memory_message(monkeypatch):
    from lib import cupy_backend

    class OutOfMemoryError(Exception):
        pass

    fake = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemoryError)))
    monkeypatch.setattr(cupy_backend, "require_cuda", lambda _: fake)

    def fail(*args):
        raise OutOfMemoryError()

    monkeypatch.setattr(cupy_backend, "_build", fail)
    with pytest.raises(RuntimeError, match="Increase -dx.*-fm SCIPY"):
        cupy_backend.build_gpu(None, None, None, None, None, None, None, None, 1)


@pytest.mark.gpu
def test_gpu_reference_boundaries(cuda_available, tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/pyscripts/gpu_parity.py"), "--boundary-only"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
