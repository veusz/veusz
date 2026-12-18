"""Install dependencies for CI's in-place builds and FITS/HDF5 self-tests.

CI installs Qt/PyQt (and sometimes NumPy) for its target platform first.
Use that same environment for setup.py build_ext instead of allowing an
isolated build to pick a different PyQt or NumPy.
"""

import subprocess
import sys
import tomllib
from pathlib import Path


def main():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as f:
        config = tomllib.load(f)
    project = config["project"]
    extras = project["optional-dependencies"]
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install",
            *config["build-system"]["requires"],
            *project["dependencies"],
            *extras["fits"],
            *extras["hdf5"],
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

