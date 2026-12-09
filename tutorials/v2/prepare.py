# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""Generate the inputs a chapter needs from earlier chapters.

The chapters call ``prepare_inputs`` in their setup cell, so this runs on its own when a chapter
is opened first; the command line is for preparing ahead, or regenerating with ``--force``.

Chapters hand data to each other through files in ``outputs/``: chapter 2 writes
the truth trajectory, chapter 3 the simulated tracking data, chapter 6 the batch
solution (the a priori of the real-data fit), chapter 9 the editing of the real
passes, and later chapters read them.

Usage (from tutorials/v2/):
    python prepare.py 06            # run what chapter 6 needs (chapters 2 and 3)
    python prepare.py 06 --force    # re-run them even if their outputs already exist

The prerequisite notebooks are executed in memory; the .ipynb files are not modified.
"""

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent

# Notebook -> files it writes that later chapters read.
PRODUCTS = {
    "02_truth_dynamics.ipynb": ["outputs/02_truth_dynamics/truth.bsp"],
    "03_tracking_data.ipynb": [
        f"outputs/03_tracking_data/{dss}_{kind}.json"
        for dss in ("DSS-14", "DSS-43", "DSS-63")
        for kind in ("range", "range-rate")
    ],
    "06_first_od_solution.ipynb": ["outputs/06_first_od_solution/solution.json"],
    "09_real_dsn_data.ipynb": ["outputs/09_real_dsn_data/editing.json"],
}

# Chapter -> notebooks whose products it reads, in the order they must run.
REQUIRES = {
    "03": ["02_truth_dynamics.ipynb"],
    "04": ["02_truth_dynamics.ipynb"],
    "05": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb"],
    "06": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb"],
    "07": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb"],
    "08": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb"],
    "10": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb", "06_first_od_solution.ipynb", "09_real_dsn_data.ipynb"],
    "11": ["02_truth_dynamics.ipynb", "03_tracking_data.ipynb", "06_first_od_solution.ipynb", "09_real_dsn_data.ipynb"],
}


def missing_products(notebook):
    return [p for p in PRODUCTS[notebook] if not (HERE / p).exists()]


def run_notebook(notebook):
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        raise ImportError("Running earlier chapters needs Jupyter's nbformat and nbclient: pip install nbclient")

    nb = nbformat.read(HERE / notebook, as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(HERE)}})
    start = time.time()
    client.execute()                     # in memory only; the notebook file is not rewritten
    print(f"  ran {notebook} in {time.time() - start:.0f} s")


def prepare_inputs(chapter, force=False, quiet=False):
    """Run the earlier chapters whose outputs ``chapter`` reads, if those outputs are missing.

    The setup cell of each chapter calls this, so a chapter can be opened on its own: when the
    outputs are there it does nothing.
    """
    chapter = str(chapter).zfill(2)
    to_run = [nb for nb in REQUIRES.get(chapter, []) if force or missing_products(nb)]
    if not to_run:
        if not quiet:
            print(f"Chapter {chapter}: the outputs of earlier chapters it reads are present.")
        return
    print(f"Chapter {chapter} reads outputs of earlier chapters; running {', '.join(to_run)} first:")
    for notebook in to_run:
        run_notebook(notebook)
    still_missing = [p for nb in REQUIRES[chapter] for p in missing_products(nb)]
    if still_missing:
        raise FileNotFoundError(f"Still missing after running the earlier chapters: {still_missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chapter", help="chapter number, e.g. 06")
    parser.add_argument("--force", action="store_true", help="re-run prerequisites even if their outputs exist")
    args = parser.parse_args()
    prepare_inputs(args.chapter, force=args.force)
    print("Done.")


if __name__ == "__main__":
    main()
