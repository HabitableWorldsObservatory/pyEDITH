## [1.8.0] - 2026-12-01

This release introduces a dedicated `Filter` architecture for wavelength and photometric bandpass handling, refactors `etc2snr` and CLI SNR calculations around filter-based observations, expands documentation with Sphinx AutoAPI and new exo-Earth/exo-Venus science tutorials, and strengthens test coverage. Backward compatibility for legacy input configurations is preserved via an automatic compatibility shim.

### Breaking Changes & Deprecations

* **Coronagraph Bandwidth Enforcement in `IMAGER` Mode:**
  * `bandwidth` is now reserved exclusively for `Filter` definitions. Added `coronagraph_bandwidth` (sourced directly from YIPs) and updated `IMAGER` mode to compare filter bandwidth against coronagraph bandwidth.
  * **Impact:** Effective imaging bandpasses may be narrower than in `v1.7.x`, which will alter exposure time estimates for `IMAGER` workflows.
* **Filter-Driven Wavelength Grids (`regrid_wavelength`, `nlambda`, `secondary_parameters`):**
  * Removed `regrid_wavelength`, `nlambda`, and `secondary_parameters`, and deprecated `nchannels`. Wavelength grids are now always regridded onto the active `Filter` bandpass.
  * **Impact:** Existing `.edith` input files using legacy parameters continue to run transparently via a built-in compatibility shim (`parse_input.py`), though users are encouraged to migrate to the new `Filter` syntax (see **Migration Notes** below).
* **Package Module Restructuring:**
  * Promoted `coronagraphs.py`, `detectors.py`, and `telescopes.py` from `src/pyEDITH/components/` to the top-level `src/pyEDITH/` namespace.
  * **Impact:** Direct imports from `pyEDITH.components.*` must be updated to `pyEDITH.*`.

### New Features & Improvements

* **Photometric `Filter` Architecture (`pyEDITH.filters`):**
  * Introduced a standalone `Filter(low, high, res)` class with built-in spectral binning (enforcing center-edge grid alignment) and helper methods to convert channel central wavelengths and bandwidths into channel edges.
  * Integrated filter parsing (`parse_filters`) directly into `Observation` and `parse_input`, supporting both explicit `Filter` definitions and automatic filter generation from legacy inputs.
  * Enforced automatic rebinning of optical throughput (`Toptical`) onto the active filter grid.
* **Spectrum & Float Support in `IMAGER` Mode:** `IMAGER` mode now accepts either a single scalar float or a full input spectrum, automatically rebinning spectra across the filter bandpass when provided, while retaining direct float evaluation for backward compatibility.
* **Multi-Filter CLI Execution & Refactored `etc2snr` (`#39`):**
  * Updated the CLI pipeline (`cli.py`) to loop directly over multiple photometric filters, setting `observation.wavelength` dynamically per filter and computing `average_over_bandpass` strictly across the filter edges (`min` to `max` `obs.wavelength`).
  * Refactored `etc2snr` to operate natively with `Filter` objects and added support for computing Signal-to-Noise Ratio (SNR) directly from reference inputs via the CLI.
* **Internal Codebase & Notation Cleanup:** Renamed internal `utils.py` helper functions for clarity.

### Bug Fixes & Dependency Management

* **Dependency Pinning (`#29`):** Pinned `yippy` (`>=2.10.2, <3`) and capped `hwoutils` (`<2`) to prevent compatibility breakages with upstream API changes.
* **Configuration & Defaults:**
  * Fixed `deepcopy` behavior when loading default configurations so user modifications do not mutate global defaults.
  * Restored default optics throughput (`Toptical`) behavior for `ToyModel` runs.
* **Test Isolation:** Fixed a test mock leak affecting `stellar_intens` when `az_avg=False` (`#35`).

### Testing & Documentation

* **New Science Tutorials (`#30`, `#31`):**
  * **Exo-Earth Spectroscopy Tutorial:** Added `tutorials/exoearth_spectroscopy_tutorial.ipynb` to assess the feasibility of distinguishing between different Earth-like spectra for a given HWO concept.
  * **Exo-Venus Imaging Tutorial:** Added `tutorials/imaging_early-vs-modern_Venus.ipynb` comparing early vs. modern Venus observations.
* **Updated Core Tutorials:** Rewrote `spectroscopy_tutorial.ipynb` and updated `imaging_tutorial.ipynb` to reflect the new `Filter` workflow and `coronagraph_bandwidth` constraints.
* **Sphinx & AutoAPI Integration (`#34`):** Migrated API documentation to Sphinx AutoAPI, added an FAQ section (`docs/source/faq.md`), added Google Colab launch buttons to notebooks, and updated ReadTheDocs build requirements.
* **Expanded Test Suite:** Added an end-to-end integration test suite (`tests/integration_tests.py`) covering CLI file execution and programmatic API workflows, plus unit tests for `Filter` (`tests/test_filters.py`) and logging (bringing branch coverage near 100%).
* **Refactored Input Files:** Reorganized reference input files in `inputs/`.

### Migration Notes

* **Updating `.edith` Configuration Files:** While legacy input files remain supported via the compatibility shim, new workflows should define filters explicitly following the new input files.
* **Re-validating `IMAGER` Exposure Times:** Because `IMAGER` mode now enforces `coronagraph_bandwidth` limits from YIPs, please re-validate saved imaging exposure time results generated with `v1.7.x`.
* **Updating Python Imports:** Replace any `from pyEDITH.components import ...` statements with `from pyEDITH import ...`.

### Looking Ahead

Planned upcoming work focuses on:
* Implementing additional EAC YAML file ingestion methods in preparation of the release of upcoming Exploratory Analytic Cases.
* Improving treatment of IFS mode.

**Full Changelog**: https://github.com/HabitableWorldsObservatory/pyEDITH/compare/v1.7.2...v1.8.0