// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Implicit integrator with Adaptive timeStepping, 15th order (IAS15)
//! 
//! Rust implementation of the "IAS15" algorithm [1] that interfaces 
//! with Python.
//! 
//! [1] H. Rein and D. S. Spiegel, "IAS15: a fast, adaptive, high-order 
//!     integrator for gravitational dynamics, accurate to machine 
//!     precision over a billion orbits," Monthly Notices of the Royal 
//!     Astronomical Society, vol. 446, no. 2, pp. 1424-1437, 2015. 
//!     Available: https://doi.org/10.1093/mnras/stu2164

use pyo3::{prelude::*};
use std::sync::Arc;

use scarabaeus_core::ias15::{IAS15, TimeInterval, SAFETY_FACTOR, EPSILON};
use scarabaeus_core::integration_event::IntegrationEvent;
use crate::integration_event::PyIntegrationEvent;

//============================================================================
// Structs & Other Methods
//============================================================================
/// enum to handle different input types for integration interval
#[derive(FromPyObject)]
enum PyTimeInterval {
    StartEnd(f64, f64),      // received start and stop times only
    Discrete(Vec<f64>)       // received discrete time points to solve along
}

impl From<PyTimeInterval> for TimeInterval {
    fn from(interval: PyTimeInterval) -> Self {
        match interval {
            PyTimeInterval::StartEnd(t0, tf) => TimeInterval::StartEnd(t0, tf),
            PyTimeInterval::Discrete(ts)     => TimeInterval::Discrete(ts),
        }
    }
}

//============================================================================
// IAS15
//============================================================================
/// struct definition
#[pyclass(name = "IAS15")]
pub struct PyIAS15(pub IAS15);

/// methods exposed to python
#[pymethods]
impl PyIAS15 {
    /// class constructor
    #[new]
    #[pyo3(signature = (dt, min_dt, dynamics, n_state = 6_usize))]
    pub fn __new__(dt: f64, min_dt: f64, dynamics: Py<PyAny>, n_state: usize) -> Self {
        // reacquire GIL to access dynamics function
        let dynamics_rs = move |t: f64, y: &[f64]| -> Vec<f64> {
            Python::attach(|py| {
                dynamics.call1(py, (t, y))
                        .expect("Dynamics function did not return a value.")
                        .extract::<Vec<f64>>(py)
                        .expect("Dynamics function did not return a list of floats.")
            })
        };

        Self(IAS15::new(dt, min_dt, Arc::new(dynamics_rs), n_state))
    }

    //// class attributes
    // constants
    #[classattr]
    const SAFETY_FACTOR: &'static f64 = &SAFETY_FACTOR;
    #[classattr]
    const EPSILON: &'static f64 = &EPSILON;

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!("IAS15 Integrator | dt: {} | min_dt: {}", self.0.dt(), self.0.min_dt())
    }

    /// run integration
    fn integrate(&mut self, py: Python<'_>, interval: PyTimeInterval, y0: Vec<f64>) -> (Vec<f64>, Vec<Vec<f64>>) {
        let interval: TimeInterval = interval.into();

        //// release global interpreter lock (GIL)
        let (times, states) = py.detach(|| -> (Vec<f64>, Vec<Vec<f64>>) {
            self.0.integrate(interval, y0)
        });

        // return solution to Python inside of GIL
        (times, states)
    }

    /// add an event to check for during integration
    fn add_event(&mut self, event: PyRef<PyIntegrationEvent>) -> () {
        let event_rs: IntegrationEvent = event.0.clone();
        self.0.add_event(event_rs);
    }

    /// set event detection tolerance
    fn set_event_tol(&mut self, tolerance: f64) -> () {
        self.0.set_event_tol(tolerance);
    }

    // events
    #[getter]
    fn events(&self) -> Vec<PyIntegrationEvent> {
        self.0.events().iter().cloned().map(PyIntegrationEvent).collect()
    }

    #[getter]
    fn logged_events(&self) -> Vec<(f64, Vec<f64>)> {
        self.0.logged_events().clone()
    }

    #[getter]
    fn event_tol(&self) -> f64 {
        self.0.event_tol()
    }
}