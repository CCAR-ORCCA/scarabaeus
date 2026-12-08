"""Download the SPICE kernels and tracking data the "Navigating OSIRIS-REx" series needs.

The series loads only the kernels listed in its metakernels: ``orex_approach.tm``
(all chapters, about 41 MB) and ``real_data.tm`` (chapters 9-11 add about 1.7 GB).
This script downloads the ones that are missing, from the links registered in
``tutorials/supplementary`` (the loader of the earlier notebooks, whose
``load_data()`` fetches every tutorial's data, 2.8 GB).

With ``--real-data`` it also downloads the three DSN passes of chapters 9-11 from the
Planetary Data System (the OSIRIS-REx radio-science bundle, TRK-2-34 files, about 31 MB),
checks each against the MD5 checksum in its PDS label, and converts it to the JSON that
Scarabaeus reads with ``trk234_to_json.py``.

Usage (from tutorials/v2/):
    python get_data.py               # chapters 0-8
    python get_data.py --real-data   # also chapters 9-11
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


# The DSN passes of chapters 9-11 (same names as scenario.JUNE_PASSES), in the PDS
# OSIRIS-REx radio-science bundle
PDS_TNF = "https://sbnarchive.psi.edu/pds4/orex/orex.radioscience/trk234_trknav/cruise"
PASSES = [
    "orex_beno_2018_158_184515_2018_158_230501_65",
    "orex_beno_2018_159_054533_2018_159_104001_35",
    "orex_beno_2018_159_183015_2018_159_230501_65",
]
TNF_DIR = file_gen.DATA_PATH / "measurements" / "raw_tnf"
JSON_DIR = TNF_DIR / "json"


def download(link, target):
    """Download link to target through a .part file, so an interrupted download leaves no target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    # the PDS server refuses Python's default User-Agent
    request = urllib.request.Request(link, headers={"User-Agent": "scarabaeus-tutorials"})
    with urllib.request.urlopen(request) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(target)


def tracking_passes():
    """Download, check and convert the DSN passes of chapters 9-11."""
    import hashlib
    import json

    from trk234_to_json import convert

    for name in PASSES:
        tnf, label, out = TNF_DIR / f"{name}.tnf", TNF_DIR / f"{name}.xml", JSON_DIR / f"{name}.json"
        if out.exists():
            print(f"  present     {out.relative_to(file_gen.DATA_PATH)}")
            continue
        for path in (label, tnf):
            if not path.exists():
                print(f"  downloading {path.name} ...", end="", flush=True)
                download(f"{PDS_TNF}/{path.name}", path)
                print(f" {path.stat().st_size / 1e6:.1f} MB")
        expected = re.search(r"<md5_checksum>([0-9a-f]+)", label.read_text()).group(1)
        if hashlib.md5(tnf.read_bytes()).hexdigest() != expected:
            tnf.unlink()
            sys.exit(f"{tnf.name}: MD5 checksum does not match its PDS label; deleted, run again")
        JSON_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(convert(tnf)))
        print(f"  converted   {out.relative_to(file_gen.DATA_PATH)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real-data", action="store_true", help="also download the kernels and DSN passes of chapters 9-11 (about 1.7 GB)")
    args = parser.parse_args()

    wanted = kernels("orex_approach.tm") + (kernels("real_data.tm") if args.real_data else [])
    links = {d.value.path: d.value.link for d in Data}
    for path in wanted:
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
    if args.real_data:
        tracking_passes()
    print("Done.")


if __name__ == "__main__":
    main()
