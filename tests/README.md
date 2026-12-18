<!-- SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder -->
<!-- SPDX-License-Identifier: ISC -->
# Testing in Scarabaeus
* [Configuration](#conf)
* [Running Tests](#oper)
* [Writing Tests](#writing)
    - [SCB Testing Philosophy](#philosophy)
    - [Testing Data and Conftest](#test_dat)
    - [Additional Resources](#resources)
* [Testing Suite](#suite)
    - [Unit Tests](#unit)
    - [Integration Tests](#integration)
    - [Functional Tests](#functional)

## Configuring the Testing Suite<a name="conf"></a>
In order to use the testing suite with VSCode, you'll need to first configure the testing window:

1. Press `Ctrl/Cmd` + `Shift` + `P` to open the VSCode command palette.
2. Search for `Python: Configure Tests` and run the command.
3. Select the `pytest` framework.
4. Select the `tests` root directory.

A beaker icon should appear in the VSCode sidebar. Select it to open the testing window. There should a series of drop down lists that look like:

```
Project: scarabaeus
├─ tests
│  ├─ suite
│  │  ├─ functional_testing
│  │  │  ├─ ...
│  │  ├─ integration_testing
│  │  │  ├─ ...
│  │  ├─ unit_testing
│  │  │  ├─ ...
```

The following sections will detail how to use this testing window as well as how to add to it by writing tests. For more information on setting up the testing window, see [VSCode's guide](https://code.visualstudio.com/docs/debugtest/testing).

Finally, the testing suite requires a few additional data files to run, see [Testing Data and the Main Conftest](#test_dat) for more. These files are tracked on the repository using Git LFS. To pull them, run the following command:
```
git lfs checkout
```
For more information on Git LFS, see [the website](https://git-lfs.com/).

## Running Tests<a name="conf"></a>
Now that the testing suite is configured, you can hover over a test in the testing window and select the the play button to the right of its name to run it. 

If a test passes, a green check mark will appear to the left of it. A failure will place a red X. Some tests may be purposefully skipped, placing a gray arrow beside the test.

Tests that are known to fail are listed in `tests/skipped_tests.txt`, grouped under the reason they fail. The root `conftest.py` skips everything on that list, so the rest of the suite runs green. Once a test is fixed, delete its line from the list.

Finally, the testing suite requires a few additional data files to run, see [Testing Data and the Main Conftest](#test_dat) for more. These files are tracked on the repository using Git LFS. To pull them, run the following command:
```
git lfs checkout
```
For more information on Git LFS, see [the website](https://git-lfs.com/).

## Running Tests<a name="conf"></a>
Now that the testing suite is configured, you can hover over a test in the testing window and select the the play button to the right of its name to run it. 

If a test passes, a green check mark will appear to the left of it. A failure will place a red X. Some tests may be purposefully skipped, placing a gray arrow beside the test.

## Writing Tests<a name="writing"></a>
### SCB Testing Philosophy<a name="philosophy"></a>
Testing tools like Scarabaeus can seem daunting at first, as not only does the code need to interface with itself correctly, but so too does that code need to produce correct results. This means that SCB tests cannot only validate by checking for correct array shapes and exception handling, but also must check for correct numerical values through the use of concepts like [testing oracles](https://en.wikipedia.org/wiki/Test_oracle) and [the Method of Manufactured Solutions](https://mooseframework.inl.gov/python/mms.html).

### Testing Data and Conftest<a name="test_dat"></a>
The Scarabaeus testing suite relies on a small set of data files to validate itself. These comprise of publically available files, with their references available in [CITATIONS.md](tests/test_data/CITATIONS.md). Kernels used throughout are all loaded via the metakernel located under `tests/test_data/kernels/testing_mk.tm`.

Additional files like dynamics configuration files and measurements are also located in this directory. All of these files are noted in the root `conftest.py` and acessible as fixtures. The root conftest acts as the single point of entrance for Pytest when starting up a testing session. It is responsible for furnishing the testing metakernel, providing testing data and constants, and a select few general SCB objects. Each subgroup of the suite (Unit, Integration, and Functional) also contains its own conftest. For more info, see the [Pytest docs](https://docs.pytest.org/en/stable/reference/fixtures.html#conftest-py-sharing-fixtures-across-multiple-files).

### Additional Resources<a name="resources"></a>
The following are a few additional resources that outline good testing practices and from which much of the SCB testing philosophy has been inspired:

- [Best Practices for Scientific Computing](https://arxiv.org/html/1210.0530v4): guidance on scientific programming as a whole
- [Pytest with Eric](https://pytest-with-eric.com/): a comprehensive guide on writing tests using Pytest
- [Rust by Example](https://doc.rust-lang.org/rust-by-example/testing.html): official guidance from Rust developers on writing Rust tests

## Scarabaeus Testing Suite<a name="suite"></a>
As laid out in the above sections, the SCB testing suite is split into three subgroups: unit testing, integration testing, and functional testing. Each serves different purposes, detailed below, and work together to ensure the health and correctness of SCB as a whole. 

### Unit Tests<a name="unit"></a>
This includes the majority of the testing suite and focuses on isolating different components of the source code as much as possible. Unit tests are compact checks on specific functionalities of classes, including their initialization, error handling, and any functions that don't rely on more complex file handling or interactions with other Scarabaeus classes. These are the low level tests that check individual capabilities across SCB.

### Integration Tests<a name="integration"></a>
These tests focus on data handling and passing like reading and writing to files. Scarabaeus relies on and writes its own files in many different formats, so integration tests are focused on maintaining a clean testing environment for examining these interactions.

### Functional Tests<a name="functional"></a>
Functional tests can be thought of as complete tests of the entire SCB workflow. They ensure that the tool is functioning correctly from end to end. They resemble full operational scripts.