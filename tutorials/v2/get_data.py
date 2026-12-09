# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""Download the SPICE kernels the "Navigating OSIRIS-REx" series needs.

The series loads only the kernels listed in its metakernel, ``orex_approach.tm`` (about
41 MB). This script downloads the ones that are missing, from the links registered in
``tutorials/supplementary`` (the loader of the earlier notebooks, whose
``load_data()`` fetches every tutorial's data, 2.8 GB).

The tracking passes and media corrections of chapters 9-11 are in the repository.

Usage (from tutorials/v2/):
    python get_data.py           # the kernels of chapters 0-11
    python get_data.py --demo    # also the 2017 Earth-flyby trajectory of plotting_demo.ipynb (15 MB)
"""

import argparse
import re
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from supplementary import file_gen  # noqa: E402
from supplementary.supp_data import Data  # noqa: E402


def kernels(metakernel):
    """Kernel paths (relative to the supplementary data folder) listed in a metakernel."""
    return ["kernels/" + k for k in re.findall(r"'\$KER/([^']+)'", (HERE / metakernel).read_text())]


def download(link, target):
    """Download link to target through a .part file, so an interrupted download leaves no target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(link, headers={"User-Agent": "scarabaeus-tutorials"})
    with urllib.request.urlopen(request) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(target)


# the flight team's reconstruction of the 2017 Earth flyby, for the B-plane of plotting_demo.ipynb
DEMO_KERNELS = ["kernels/scenario/orx_170501_180710_171005_od027_v1.bsp"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--demo", action="store_true", help="also download the kernels of plotting_demo.ipynb")
    args = parser.parse_args()
    links = {d.value.path: d.value.link for d in Data}
    for path in kernels("orex_approach.tm") + (DEMO_KERNELS if args.demo else []):
        target = file_gen.DATA_PATH / path
        if target.exists():
            print(f"  present     {path}")
            continue
        link = links.get(path)
        if link is None:
            sys.exit(f"No download link registered for {path} in tutorials/supplementary/supp_data.py")
        print(f"  downloading {path} ...", end="", flush=True)
        download(link, target)
        print(f" {target.stat().st_size / 1e6:.1f} MB")
    print("Done.")


if __name__ == "__main__":
    main()
