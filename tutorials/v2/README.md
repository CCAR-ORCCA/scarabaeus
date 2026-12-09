# Scarabaeus tutorials (v2)

## Navigating OSIRIS-REx

One scenario, start to finish: OSIRIS-REx on approach to Bennu, June 1–8, 2018, simulated (chapters 0–8), then the real DSN passes of June 7–8 (chapters 9–11) and one of July 2 (chapter 11).

| # | Notebook |
|---|---|
| 0 | [Quickstart](00_quickstart.ipynb) |
| 1 | [The scenario](01_scenario.ipynb) |
| 2 | [Truth: dynamics & propagation](02_truth_dynamics.ipynb) |
| 3 | [Tracking data I: simulating measurements](03_tracking_data.ipynb) |
| 4 | [The filter's dynamics model](04_filter_dynamics.ipynb) |
| 5 | [The filter's measurement model](05_filter_measurements.ipynb) |
| 6 | [First OD solution](06_first_od_solution.ipynb) |
| 7 | [Sequential filtering & process noise](07_sequential_filtering.ipynb) |
| 8 | [Estimating parameters: SRP scale factor & consider covariance](08_estimating_more.ipynb) |
| 9 | [Real data I: from tracking files to residuals](09_real_dsn_data.ipynb) |
| 10 | [Real data II: a multi-pass fit](10_real_data_fit.ipynb) |
| 11 | [Real data III: is the solution any good?](11_real_data_prediction.ipynb) |

## Running

0. The notebooks target the Scarabaeus sync of 2026-12-08 (`sync/internal-2026-12-08`, the release after 2.0); they do not run on 2.0. On recent macOS, build the Rust extension with `CARGO_PROFILE_RELEASE_STRIP=none`, so the linker keeps its symbols.
1. Download the data once, from this folder (`tutorials/v2/`):
   ```bash
   python get_data.py               # the SPICE kernels, about 41 MB
   python get_data.py --demo        # also the kernel of plotting_demo.ipynb, 15 MB
   ```
   The four DSN passes of chapters 9–11 (from the OSIRIS-REx radio-science bundle of the Planetary Data System, converted from TRK-2-34 to JSON) and the media-correction files are in the repository, under `../supplementary/supp_data/measurements/`. (`load_data()` in `tutorials/supplementary` fetches the data of every tutorial, 2.8 GB; the series does not need it.)
2. Run the notebooks **from this folder** (`tutorials/v2/`): the metakernel `orex_approach.tm` and `scenario.py` use paths relative to it.

The objects chapters 1–5 build on the page (epochs, spacecraft, stations, measurement models, a-priori state and covariance) are collected in `scenario.py`, and so are the real-data pieces of chapters 9 and 10 (`real_tracking`, `save_editing` / `load_editing`, `real_data_fit`), with `position_error` for chapters 7 and 8 and `prepare_inputs` for the setup cells. From chapter 2 on, setup cells import from it what earlier chapters built (chapters 2–5 still build their own new objects on the page; chapters 6–9 import everything they reuse). Keep the module in sync with the chapter code.

Each notebook writes its products to `outputs/<notebook>/` (git-ignored).

### Starting at a later chapter

Chapters 3–8, 10 and 11 read files produced by earlier chapters (chapter 2's truth trajectory, chapter 3's tracking data, chapter 6's batch solution, chapter 9's editing of the real passes). Each chapter's setup cell calls `prepare_inputs()` from `scenario.py`, which runs the earlier chapters it needs if their outputs are missing (in memory: the notebooks are not modified), so any chapter can be opened first. From the command line:

```bash
python scenario.py 06            # run what chapter 6 needs, if missing (about 15 s)
python scenario.py 06 --force    # regenerate even if the outputs already exist
```

## Known limitations

Library features the notebooks work around until they are added to Scarabaeus:

- **Progress output.** The filters and measurement models print progress that cannot be switched off yet, so the cells that run them start with `%%capture`.
- **Results of earlier fits.** Reading `state_est` of a solution after a later fit of the same spacecraft returns the later fit's values, so the chapters read each solution right after its fit.
- **Saved solutions.** `SolutionOD.save` writes files that cannot be read back into a `SolutionOD` yet, so chapter 7 refits chapter 6's batch solution instead of loading it, and chapter 10 reads chapter 6's estimate from the JSON (`simulated_apriori` in `scenario.py`).
- **Real-data workflow.** No file format for an edited, weighted measurement set (chapter 9 saves flags and weights to JSON for chapter 10); no one-call prediction of a new pass (chapter 11 propagates the estimate to its own SPK and computes h P hᵀ from the model partials).
