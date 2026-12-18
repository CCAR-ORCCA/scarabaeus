// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC
use pyo3::prelude::*;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};

use scarabaeus_core::ephemeris_cache::EphemerisCache;

//============================================================================
// Ephemeris Cache
//============================================================================
/// Chebyshev ephemeris for a set of bodies, read out of the loaded SPKs.
///
/// Positions only: the models that use them (third-body gravity, SRP) do their
/// own dynamics.
#[pyclass(name = "EphemerisCache")]
pub struct PyEphemerisCache(pub EphemerisCache);

/// methods exposed to python
#[pymethods]
impl PyEphemerisCache {
    /// class constructor
    #[new]
    #[pyo3(signature = (body_coeffs, body_ids, center_ids))]
    pub fn __new__(
        body_coeffs: Vec<Vec<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)>>,
        body_ids   : Vec<i32>,
        center_ids : Vec<i32>,
    ) -> Self {
        Self(EphemerisCache::new(body_coeffs, body_ids, center_ids))
    }

    #[getter]
    fn ids(&self) -> Vec<i32> {
        self.0.ids.clone()
    }

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!("EphemerisCache | primary: {} | bodies: {:?} | centers: {:?}",
                self.0.ids.first().unwrap_or(&-1),
                self.0.ids,
                self.0.centers)
    }

    /// Position of `target_id` relative to `observer_id` at time `t` [km],
    /// in the SPK native frame (J2000). Both bodies must be in the cache.
    fn get_relative_position(
        &self,
        target_id: i32,
        observer_id: i32,
        t: f64,
    ) -> PyResult<[f64; 3]> {
        let t_idx: usize = self.body_index(target_id)?;
        let o_idx: usize = self.body_index(observer_id)?;

        let t_pos: [f64; 3] = self.0.get_pos(t_idx, t)
            .map_err(|e: Box<dyn std::error::Error>|
                pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let o_pos: [f64; 3] = self.0.get_pos(o_idx, t)
            .map_err(|e: Box<dyn std::error::Error>|
                pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        Ok([t_pos[0] - o_pos[0], t_pos[1] - o_pos[1], t_pos[2] - o_pos[2]])
    }

    /// Positions of `target_ids` relative to `observer_id` at time `t` [km],
    /// in the SPK native frame (J2000), one row per target. The batched
    /// `get_relative_position`, for models that need several bodies per call.
    fn get_relative_positions<'py>(
        &self,
        py: Python<'py>,
        target_ids: Vec<i32>,
        observer_id: i32,
        t: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let to_py = |e: Box<dyn std::error::Error>|
            pyo3::exceptions::PyRuntimeError::new_err(e.to_string());

        let o_pos: [f64; 3] = self.0.get_pos(self.body_index(observer_id)?, t).map_err(to_py)?;

        let mut rel: Array2<f64> = Array2::zeros((target_ids.len(), 3));
        for (i, &target_id) in target_ids.iter().enumerate() {
            let t_pos: [f64; 3] = self.0.get_pos(self.body_index(target_id)?, t).map_err(to_py)?;
            for k in 0..3 {
                rel[[i, k]] = t_pos[k] - o_pos[k];
            }
        }

        Ok(rel.into_pyarray(py))
    }
}

/// rust-only methods
impl PyEphemerisCache {
    /// Cache index of `body_id`.
    pub fn body_index(&self, body_id: i32) -> PyResult<usize> {
        self.0.body_index(body_id)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}