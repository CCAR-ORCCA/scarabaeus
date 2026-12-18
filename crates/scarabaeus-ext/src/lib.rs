// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Scarabaeus Rust Bindings
//! 
//! Rust code bound to Scarabaeus Python front end.

use pyo3::prelude::*;

mod ias15; mod integration_event;
pub use ias15::PyIAS15;
pub use integration_event::PyIntegrationEvent;

mod ephemeris_cache;
pub use ephemeris_cache::PyEphemerisCache;

mod spherical_harmonics;
pub use spherical_harmonics::PySphericalHarmonics;

mod nplate_srp;
pub use nplate_srp::PyNPlateSRP;

mod polyhedron_gravity;
pub use polyhedron_gravity::PyPolyhedronGravity;

mod polyhedron_harmonics;
pub use polyhedron_harmonics::PyPolyhedronHarmonics;

mod units;
pub use units::{PyDimensions, PyUnits, UnitlessFactorError};

/// bind Rust structs to Python as classes
#[pymodule]
#[pyo3(name = "rust")]
fn rust<'py>(py: Python, m: &Bound<'py, PyModule>) -> PyResult<()> {
    // integrator
    m.add_class::<PyIAS15>()?;
    m.add_class::<PyIntegrationEvent>()?;
    m.add_class::<PyEphemerisCache>()?;

    // dynamics
    m.add_class::<PySphericalHarmonics>()?;
    m.add_class::<PyNPlateSRP>()?;
    m.add_class::<PyPolyhedronGravity>()?;
    m.add_class::<PyPolyhedronHarmonics>()?;

    // units
    m.add_class::<PyUnits>()?;
    m.add_class::<PyDimensions>()?;
    m.add("UnitlessFactorError", py.get_type::<UnitlessFactorError>())?;

    // return
    Ok(())
}