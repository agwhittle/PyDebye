"""Run with an installed wheel, from outside the checkout."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pydebye.cli

with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    subprocess.run(["pydebye", "--help"], cwd=work, check=True)
    (work / "atoms.dump").write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 8\n0 8\n0 8\n"
        "ITEM: ATOMS id type x y z\n1 1 1 1 1\n"
    )
    subprocess.run(["pydebye", "atoms.dump", "-dr", "0.01",
                    "-smin", "0.1", "-smax", "0.8", "-spts", "8"],
                   cwd=work, check=True, timeout=120)
    spectrum = np.loadtxt(work / "spectrum.dat")
    assert spectrum.shape == (8, 2)
    assert np.isfinite(spectrum).all()
    s = np.linspace(0.1, 0.8, 8)
    np.testing.assert_allclose(spectrum[:, 0], s, rtol=0, atol=1e-15)
    np.testing.assert_allclose(spectrum[:, 1], np.sinc(s * 0.01), rtol=1e-10, atol=1e-12)
print("Installed package:", pydebye.cli.__file__)
