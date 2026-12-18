// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Integration Event
//! 
//! Defines an event used by IAS15 to search for during integration.
//! Note that builtins are currently unsupported. Event detection function
//! must be defined in Python and passed to this struct. 

use pyo3::{prelude::*};
use std::sync::Arc;
use scarabaeus_core::integration_event::IntegrationEvent;

//============================================================================
// Macros 
//============================================================================
// macro_rules! gen_builtins_binding {
//     #[pymethods]
//     ( $( ($builtin_name: ident, $detector: fn) ),* ) = {
//         $(
//             fn $builtin_name(v: $detector) {
//                 Event.__new__()
//             }
//         )
//     }
// }

/// enum to handle event finding functions defined either in Python or Rust
// enum EventFinder {
//     PyFinder(Arc<Py<PyAny>>),
//     RustFinder(fn())
// }

//============================================================================
// Events 
//============================================================================
/// An event that IAS15 searches for during integration.
///
/// The user supplies a Python callable (`event_finder`) that maps `(t, y)` to a
/// scalar.  IAS15 calls [`evaluate`] at each accepted step; when the scalar
/// crosses zero in the requested direction the event is flagged and, if
/// `is_terminal`, integration stops.
#[pyclass(name = "IntegrationEvent", skip_from_py_object)]
#[derive(Clone)]
pub struct PyIntegrationEvent(pub IntegrationEvent);

// methods exposed to python
#[pymethods]
impl PyIntegrationEvent {
    /// class constructor
    #[new]
    #[pyo3(signature = (event_finder, find_increasing, find_decreasing, 
                        is_terminal = false))]
    pub fn __new__(event_finder: Py<PyAny>, find_increasing: bool, find_decreasing: bool, is_terminal: bool) -> Self {
        let event_finder_rs = move |t: f64, y: &[f64]| -> f64 {
            Python::attach(|py: Python<'_>| {
                event_finder.call1(py, (t, y))
                        .expect("Dynamics function did not return a value.")
                        .extract::<f64>(py)
                        .expect("Dynamics function did not return a list of floats.")
            })
        };

        Self(IntegrationEvent::new(Arc::new(event_finder_rs), find_increasing, find_decreasing, is_terminal))
    }

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!("IAS15 Event\nfind_increasing: {}\nfind_decreasing: {}\nis_terminal: {}", 
                 self.0.find_increasing(), self.0.find_decreasing(), self.0.is_terminal())
    }
}

//============================================================================
// Built-in Events 
//============================================================================
// generate alternate constructors for each built-in event
// gen_builtins_binding(Periapsis, detect_periapsis)
// gen_builtins_binding(Apoapsis, detect_apoapsis)