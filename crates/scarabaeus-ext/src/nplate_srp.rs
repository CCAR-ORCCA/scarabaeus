// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

use scarabaeus_core::nplate_srp::NPlateSRP;

//============================================================================
// N-Plate SRP Core
//============================================================================
/// N-plate SRP acceleration and partials.
///
/// Computational core of `nPlateSRP`: the per-plate illumination sums for the
/// acceleration and its position / velocity Jacobians, including the SC-fixed
/// <-> inertial mapping. Attitude resolution, the Sun ephemeris and the
/// eta_srp / mass lookup stay on the Python side, which passes in the
/// Sun->body vector (inertial), the body->inertial DCM (and its state
/// derivatives when the attitude follows the state), the effective
/// eta_srp / mass, and the plate normals (SC-fixed) for each evaluation.
/// A double-sided plate lit from behind acts as a plate with the opposite
/// normal (both faces share the optical coefficients).
///
/// The acceleration kernel is generic over `num_dual::DualNum<f64>` (`f64` in
/// production, `Dual64` for `compute_partials_ad`), so the dual-number partials
/// differentiate the very expressions that compute the acceleration.
#[pyclass(name = "NPlateSRPCore")]
#[derive(Clone)]
pub struct PyNPlateSRP(pub NPlateSRP);

/// methods exposed to python
#[pymethods]
impl PyNPlateSRP {
    /// class constructor
    #[new]
    #[pyo3(signature = (p_srp, areas, diff_ref, spec_ref, double_sided=None))]
    pub fn __new__(
        p_srp: f64,
        areas: PyReadonlyArray1<'_, f64>,
        diff_ref: PyReadonlyArray1<'_, f64>,
        spec_ref: PyReadonlyArray1<'_, f64>,
        double_sided: Option<Vec<bool>>,
    ) -> PyResult<Self> {
        let areas: Vec<f64> = areas.as_array().to_vec();
        let diff_ref: Vec<f64> = diff_ref.as_array().to_vec();
        let spec_ref: Vec<f64> = spec_ref.as_array().to_vec();
        NPlateSRP::new(p_srp, areas, diff_ref, spec_ref, double_sided)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!(
            "NPlateSRPCore | plates: {} | P_SRP: {:e}",
            self.0.areas.len(),
            self.0.p_srp
        )
    }

    /// shallow/deep copy support so owning Python objects stay copyable
    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// SRP acceleration in the inertial frame [km/s^2].
    ///
    /// `sun2body` is the Sun->spacecraft vector (inertial) [km], `dcm_b2i` the
    /// SC-fixed -> inertial DCM, `normals` the (N, 3) SC-fixed plate outward
    /// normals (not necessarily unit).
    fn compute_acceleration(
        &self,
        sun2body: [f64; 3],
        dcm_b2i: PyReadonlyArray2<'_, f64>,
        eta_srp: f64,
        mass: f64,
        normals: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<[f64; 3]> {
        let m = to_mat3(&dcm_b2i)?;
        self.0
            .compute_acceleration(sun2body, &m, eta_srp, mass, &normals.as_array())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Inertial position Jacobian da/dr [1/s^2], row-major, analytical.
    ///
    /// With the attitude fixed, da/dr = -DCM @ dT/ds @ DCM^T, with
    /// s = -DCM^T sun2body the SC-fixed body->Sun vector and T the SC-fixed
    /// acceleration. When the attitude follows the position (nadir pointing),
    /// `dcm_dr` is the (3, 3, 3) derivative dcm_dr[j, i, k] = dDCM[i, j]/dr_k
    /// and the attitude terms of `attitude_jacobian` are added.
    #[pyo3(signature = (sun2body, dcm_b2i, eta_srp, mass, normals, dcm_dr=None))]
    fn compute_jacobian(
        &self,
        sun2body: [f64; 3],
        dcm_b2i: PyReadonlyArray2<'_, f64>,
        eta_srp: f64,
        mass: f64,
        normals: PyReadonlyArray2<'_, f64>,
        dcm_dr: Option<PyReadonlyArray3<'_, f64>>,
    ) -> PyResult<[f64; 9]> {
        let m = to_mat3(&dcm_b2i)?;
        let d = dcm_dr.map(|d| to_dcm_derivative(&d)).transpose()?;
        self.0
            .compute_jacobian(sun2body, &m, eta_srp, mass, &normals.as_array(), d.as_ref())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Inertial velocity Jacobian da/dv [1/s], row-major, analytical.
    ///
    /// The acceleration depends on the velocity only through the attitude, so
    /// this is the `attitude_jacobian` of `dcm_dv`, the (3, 3, 3) derivative
    /// dcm_dv[j, i, k] = dDCM[i, j]/dv_k (nadir pointing).
    fn compute_jacobian_by_velocity(
        &self,
        sun2body: [f64; 3],
        dcm_b2i: PyReadonlyArray2<'_, f64>,
        eta_srp: f64,
        mass: f64,
        normals: PyReadonlyArray2<'_, f64>,
        dcm_dv: PyReadonlyArray3<'_, f64>,
    ) -> PyResult<[f64; 9]> {
        let m = to_mat3(&dcm_b2i)?;
        let d = to_dcm_derivative(&dcm_dv)?;
        self.0
            .compute_jacobian_by_velocity(sun2body, &m, eta_srp, mass, &normals.as_array(), &d)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Inertial Jacobians da/dr [1/s^2] and da/dv [1/s] (row-major) and
    /// da/deta_srp [km/s^2], via forward-mode automatic differentiation (dual
    /// numbers) of `compute_acceleration`. Each position component is seeded
    /// in turn (d sun2body / d r = I), together with the DCM through `dcm_dr`
    /// when the attitude follows the position; each velocity component seeds
    /// only the DCM, through `dcm_dv` (da/dv = 0 without it); then eta_srp.
    ///
    /// Independent of the analytical `compute_jacobian`,
    /// `compute_jacobian_by_velocity` and the `a / eta` partial; the pairs
    /// must agree. Normals, mass and the Sun position are held fixed, and the
    /// DCM derivatives are taken as given.
    #[pyo3(signature = (sun2body, dcm_b2i, eta_srp, mass, normals, dcm_dr=None, dcm_dv=None))]
    fn compute_partials_ad(
        &self,
        sun2body: [f64; 3],
        dcm_b2i: PyReadonlyArray2<'_, f64>,
        eta_srp: f64,
        mass: f64,
        normals: PyReadonlyArray2<'_, f64>,
        dcm_dr: Option<PyReadonlyArray3<'_, f64>>,
        dcm_dv: Option<PyReadonlyArray3<'_, f64>>,
    ) -> PyResult<([f64; 9], [f64; 9], [f64; 3])> {
        let c = to_mat3(&dcm_b2i)?;
        let dcm_dr = dcm_dr.map(|d| to_dcm_derivative(&d)).transpose()?;
        let dcm_dv = dcm_dv.map(|d| to_dcm_derivative(&d)).transpose()?;
        let normals = normals.as_array();
        self.0
            .compute_partials_ad(
                sun2body,
                &c,
                eta_srp,
                mass,
                &normals,
                dcm_dr.as_ref(),
                dcm_dv.as_ref(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

/// Read the SC-fixed -> inertial DCM into a fixed array.
fn to_mat3(m: &PyReadonlyArray2<'_, f64>) -> PyResult<[[f64; 3]; 3]> {
    let v = m.as_array();
    if v.shape() != [3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "dcm_b2i must be (3, 3); got {:?}",
            v.shape()
        )));
    }
    Ok([
        [v[[0, 0]], v[[0, 1]], v[[0, 2]]],
        [v[[1, 0]], v[[1, 1]], v[[1, 2]]],
        [v[[2, 0]], v[[2, 1]], v[[2, 2]]],
    ])
}

/// Read a (3, 3, 3) DCM derivative, d[j][i][k] = dDCM[i, j]/dq_k.
fn to_dcm_derivative(d: &PyReadonlyArray3<'_, f64>) -> PyResult<[[[f64; 3]; 3]; 3]> {
    let v = d.as_array();
    if v.shape() != [3, 3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "DCM derivative must be (3, 3, 3); got {:?}",
            v.shape()
        )));
    }
    let mut out = [[[0.0_f64; 3]; 3]; 3];
    for j in 0..3 {
        for i in 0..3 {
            for k in 0..3 {
                out[j][i][k] = v[[j, i, k]];
            }
        }
    }
    Ok(out)
}