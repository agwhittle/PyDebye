"""Optional single-device double-precision FFT backend.

Geometry, Sobol sampling, coordinate conversion and deposition remain shared
with the CPU. Only initial density construction runs on the host; repeated
phase modulation, FFTs, intensities and shell accumulation stay on the device.
"""
import numpy as np


def require_cuda(nprocs=1):
    if nprocs != 1:
        raise RuntimeError("CUPY supports one MPI rank only; run without mpirun or use -n 1.")
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("CUPY requires optional CuPy and NVIDIA CUDA. Install a CuPy wheel "
                           "matching your CUDA version, or select -fm SCIPY.") from exc
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no NVIDIA CUDA devices found")
        cp.cuda.Device().use()
    except Exception as exc:
        raise RuntimeError("CUPY cannot initialize NVIDIA CUDA; check the driver, device "
                           "visibility and CuPy installation, or use -fm SCIPY.") from exc
    return cp


# Compile without implicit contraction/reassociation. The only fused operation
# is the explicitly required binary64 FMA in the shell compatibility contract.
GEOMETRY = r'''
extern "C" __global__ void geometry(
    long long n, long long ny, long long nz, long long nx,
    const double* b, const double* shift, double reciprocal,
    long long* bins, double* vectors, double* radius2) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    long long i = t/(ny*nz), j = (t/nz)%ny, k = t%nz;
    if (i >= nx/2) i -= nx;
    if (j >= ny/2) j -= ny;
    if (k >= nz/2) k -= nz;
    double x = ((i*b[0] + j*b[3]) + k*b[6]) - shift[0];
    double y = ((i*b[1] + j*b[4]) + k*b[7]) - shift[1];
    double z = ((i*b[2] + j*b[5]) + k*b[8]) - shift[2];
    double squared = __fma_rn(x, x, y*y) + z*z;
    bins[t] = (long long)(__dsqrt_rn(squared) * reciprocal);
    vectors[3*t] = x; vectors[3*t+1] = y; vectors[3*t+2] = z;
    // Export uses the CPU's unfused mathematical squared-radius expression.
    radius2[t] = (x*x + y*y) + z*z;
}
'''


def build_gpu(model, width, shifts, export, kmin, kmax, threshold, sparsity, nprocs):
    cp = require_cuda(nprocs)
    try:
        return _build(cp, model, width, shifts, export, kmin, kmax, threshold, sparsity)
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise RuntimeError("CUPY ran out of GPU memory. Increase -dx, reduce the input size, "
                           "free device memory, or use -fm SCIPY.") from exc
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError(f"CUPY CUDA execution failed ({exc}); check device memory and "
                           "the CUDA driver, or use -fm SCIPY.") from exc
    except cp.cuda.cufft.CuFFTError as exc:
        raise RuntimeError(f"CUPY cuFFT failed ({exc}); free GPU/workspace memory, increase "
                           "-dx, or use -fm SCIPY.") from exc
    except cp.cuda.compiler.CompileException as exc:
        raise RuntimeError("CUPY could not compile its CUDA kernel; check the CUDA/NVRTC "
                           "installation and matching CuPy wheel, or use -fm SCIPY.") from exc


def shell_geometry(cp):
    """The production kernel, also exercised by the boundary regression."""
    return cp.RawKernel(GEOMETRY, "geometry", options=("--fmad=false",))


def _build(cp, model, width, shifts, export, kmin, kmax, threshold, sparsity):
    from .structurefactor import jSOAS_xyz_to_voxel, jSOAS_voxel_tri

    shape = tuple(int(x) for x in model.global_shape)
    n = int(np.prod(shape))
    nbins = int(model.kmax / width) + 1
    # A lower bound only: cuFFT workspaces and temporary reductions need more.
    free, _ = cp.cuda.runtime.memGetInfo()
    if n * 80 > free:
        raise RuntimeError("CUPY has insufficient free GPU memory for the voxel grid; "
                           "increase -dx, free GPU memory, or use -fm SCIPY.")

    # Reuse the exact CPU kernel, including its interpolation, modulo wrapping,
    # and coordinate convention. Never replace it with nearest-grid deposition.
    xyz = model.readfile.xyz.copy()
    jSOAS_xyz_to_voxel(xyz, model.iacell)
    density = np.zeros(shape, dtype=np.complex128)
    kernel = model.SOAS_kernel(model.acell, tri=True)
    jSOAS_voxel_tri(kernel, xyz, density, model.global_shape, 0)
    base = cp.asarray(density)
    del density
    # inv(cell).T is normally Fortran-contiguous; RawKernel indexes row-major.
    b = cp.asarray(model.bmat, order="C")
    bins = cp.empty(n, dtype=cp.int64)
    vectors = cp.empty((n, 3), dtype=cp.float64)
    radius2 = cp.empty(n, dtype=cp.float64)
    sums = cp.zeros(nbins, dtype=cp.float64)
    counts = cp.zeros(nbins, dtype=cp.int64)
    geometry = shell_geometry(cp)
    reciprocal_width = np.float64(1.0 / width)
    axes = [cp.arange(size, dtype=cp.float64) / size for size in shape]
    rows = []

    def reduced():
        # Only O(number of shells) crosses to the host. Shared CPU correction
        # preserves exactly the existing Gaussian correction and shell grid.
        return model.reduce_spectrum(cp.asnumpy(sums), cp.asnumpy(counts), width, model.acell)

    for index, shift in enumerate(shifts):
        if index:
            phase = (axes[0][:, None, None] * shift[0]
                     + axes[1][None, :, None] * shift[1]
                     + axes[2][None, None, :] * shift[2])
            field = base * cp.exp((2j * np.pi) * phase)
            del phase
        else:
            field = base
        # cuFFT's backward norm means an unnormalized forward transform, like
        # SciPy and FFTW's normalized transform multiplied by nvox in the CPU.
        model.uvox = cp.fft.fftn(field, norm="backward")
        intensity = (model.uvox.real**2 + model.uvox.imag**2).ravel()
        kshift = cp.asarray(model.bmat @ shift)
        geometry(((n + 255)//256,), (256,),
                 (np.int64(n), np.int64(shape[1]), np.int64(shape[2]), np.int64(shape[0]),
                  b, kshift, reciprocal_width, bins, vectors, radius2))
        sums += cp.bincount(bins, weights=intensity, minlength=nbins)
        counts += cp.bincount(bins, minlength=nbins).astype(cp.int64)
        if export:
            if index == 0 and threshold == 0:
                grid, spec, populations = reduced()
                threshold = model.determine_threshold(sparsity, kmin, kmax, grid, spec, populations)
            selected = (intensity >= threshold) & (radius2 >= kmin*kmin) & (radius2 <= kmax*kmax)
            # Boolean indexing preserves CPU C-order traversal and sample order.
            rows.append(cp.asnumpy(cp.column_stack((vectors[selected], intensity[selected]))))
        del field, intensity

    grid, spectrum, populations = reduced()
    model.spectrum = np.c_[grid, spectrum, populations]
    last = np.nonzero(populations)[0][-1]
    model.spectrum = model.spectrum[:last]  # preserve existing output compatibility
    if export:
        pattern = np.concatenate(rows)
        with open(f"{export}.0.xyz", "w") as stream:
            stream.write(f"{len(pattern)}\n# kx ky kz intensity\n")
            np.savetxt(stream, pattern, fmt="%16.8e %16.8e %16.8e %16.8e")
    cp.cuda.get_current_stream().synchronize()
    return 0
