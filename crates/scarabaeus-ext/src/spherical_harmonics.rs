// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::prelude::*;

use scarabaeus_core::spherical_harmonics::SphericalHarmonics;

//============================================================================
// Spherical Harmonics Core
//============================================================================
/// Body-fixed spherical-harmonics kernels (normalized coefficients only).
///
/// This is the computational core of `SphericalHarmonicsGravity`: the
/// normalized Cunningham B_nm recurrence (Montenbruck & Gill, Satellite Orbits,
/// Sec. 3.2), the acceleration sum, the position Jacobian,
/// and the partials with respect to the C_nm / S_nm coefficients.  Everything
/// frame- or SPICE-related (rotations, ephemerides, estimated-parameter
/// handling) stays on the Python side, which passes in the body-fixed
/// position and the effective mu / C_nm / S_nm for each evaluation.
///
/// All per-(n, m) normalization factors — which depend only on degree/order,
/// never on position — are precomputed once in the constructor and reused on
/// every evaluation, so the hot loops do array lookups instead of tens of
/// thousands of `sqrt` calls per RHS step.
///
/// The `*_rf` methods additionally rotate the body-fixed result into the
/// reference frame (given the body-fixed -> reference-frame DCM) so the Python
/// side does not pay numpy overhead for those 3x3 products.
///
/// Floating-point expressions were ported term by term from the original
/// Python implementation (same association order, `powf` for `**`), which
/// they matched to machine precision; that Python path has since been removed.
///
/// The B_nm recurrence and the acceleration sum are generic over
/// `num_dual::DualNum<f64>` (`f64` in production, `Dual64` for the `*_ad_*`
/// checks), so the dual-number partials differentiate the very expressions
/// that compute the acceleration.
#[pyclass(name = "SphericalHarmonicsCore")]
#[derive(Clone)]
pub struct PySphericalHarmonics(pub SphericalHarmonics);

/// methods exposed to python
#[pymethods]
impl PySphericalHarmonics {
    /// class constructor — precomputes all degree/order-only factors.
    #[new]
    #[pyo3(signature = (order, r_ref))]
    pub fn __new__(order: usize, r_ref: f64) -> Self {
        Self(SphericalHarmonics::new(order, r_ref))
    }

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!(
            "SphericalHarmonicsCore | order: {} | r_ref: {} km",
            self.0.order, self.0.r_ref
        )
    }

    /// shallow/deep copy support so owning Python objects stay copyable
    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Normalized exterior B_nm matrices for a body-fixed position [km].
    /// Returns (real, imag), each of shape (order+3, order+3).
    fn compute_bnm<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
        let (br, bi) = self.0.compute_bnm(r_bf);
        (br.into_pyarray(py), bi.into_pyarray(py))
    }

    /// Acceleration in the body-fixed frame [km/s^2].
    /// Returns ([ax, ay, az], bnm_real, bnm_imag).
    fn compute_acceleration_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        [f64; 3],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        let (acc, br, bi) =
            self.0.compute_acceleration_bf(r_bf, mu, &cnm.as_array(), &snm.as_array());
        Ok((acc, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// Acceleration rotated into the reference frame [km/s^2].
    /// `r_b2rf` is the body-fixed -> reference-frame DCM.
    /// Returns ([ax, ay, az]_rf, bnm_real, bnm_imag).
    fn compute_acceleration_rf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        r_b2rf: PyReadonlyArray2<'py, f64>,
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        [f64; 3],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        let r = Self::to_mat3(&r_b2rf);
        let (acc_rf, br, bi) =
            self.0.compute_acceleration_rf(r_bf, &r, mu, &cnm.as_array(), &snm.as_array());
        Ok((acc_rf, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// Fused acceleration + da/dr on a single B_nm pass, body-fixed frame.
    /// The jacobian uses `mu_jac`/`cnm_jac`/`snm_jac` when given (nominal
    /// coefficients while the acceleration uses estimated ones), otherwise
    /// the acceleration's values.
    /// Returns ([ax, ay, az], [d00..d22], bnm_real, bnm_imag).
    #[pyo3(signature = (r_bf, mu, cnm, snm, mu_jac=None, cnm_jac=None, snm_jac=None))]
    fn compute_accel_and_jacobian_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
        mu_jac: Option<f64>,
        cnm_jac: Option<PyReadonlyArray2<'py, f64>>,
        snm_jac: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        [f64; 3],
        [f64; 9],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        if let (Some(cj), Some(sj)) = (&cnm_jac, &snm_jac) {
            self.check_coeff_dims(cj, sj)?;
        }
        let cj = cnm_jac.as_ref().map(|a| a.as_array());
        let sj = snm_jac.as_ref().map(|a| a.as_array());
        let (acc, jac, br, bi) = self.0.compute_accel_and_jacobian_bf(
            r_bf,
            mu,
            &cnm.as_array(),
            &snm.as_array(),
            mu_jac,
            cj.as_ref(),
            sj.as_ref(),
        );
        Ok((acc, jac, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// Fused acceleration + da/dr, both rotated into the reference frame.
    /// `r_b2rf` is the body-fixed -> reference-frame DCM. Acceleration is
    /// rotated as R @ a; the Jacobian as R @ J @ R^T.
    /// Returns ([ax, ay, az]_rf, [d00..d22]_rf, bnm_real, bnm_imag).
    #[pyo3(signature = (r_bf, r_b2rf, mu, cnm, snm, mu_jac=None, cnm_jac=None, snm_jac=None))]
    fn compute_accel_and_jacobian_rf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        r_b2rf: PyReadonlyArray2<'py, f64>,
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
        mu_jac: Option<f64>,
        cnm_jac: Option<PyReadonlyArray2<'py, f64>>,
        snm_jac: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        [f64; 3],
        [f64; 9],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        if let (Some(cj), Some(sj)) = (&cnm_jac, &snm_jac) {
            self.check_coeff_dims(cj, sj)?;
        }
        let r = Self::to_mat3(&r_b2rf);
        let cj = cnm_jac.as_ref().map(|a| a.as_array());
        let sj = snm_jac.as_ref().map(|a| a.as_array());
        let (acc_rf, jac_rf, br, bi) = self.0.compute_accel_and_jacobian_rf(
            r_bf,
            &r,
            mu,
            &cnm.as_array(),
            &snm.as_array(),
            mu_jac,
            cj.as_ref(),
            sj.as_ref(),
        );
        Ok((acc_rf, jac_rf, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// da/dr in the body-fixed frame [1/s^2], row-major.
    /// Returns ([d00, d01, d02, d10, d11, d12, d20, d21, d22], bnm_real, bnm_imag).
    fn compute_jacobian_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        [f64; 9],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        let (jac, br, bi) =
            self.0.compute_jacobian_bf(r_bf, mu, &cnm.as_array(), &snm.as_array());
        Ok((jac, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// da/dr rotated into the reference frame [1/s^2], row-major (R @ J @ R^T).
    /// Returns (jac_rf[9], bnm_real, bnm_imag).
    fn compute_jacobian_rf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        r_b2rf: PyReadonlyArray2<'py, f64>,
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        [f64; 9],
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        self.check_coeff_dims(&cnm, &snm)?;
        let r = Self::to_mat3(&r_b2rf);
        let (jac_rf, br, bi) =
            self.0.compute_jacobian_rf(r_bf, &r, mu, &cnm.as_array(), &snm.as_array());
        Ok((jac_rf, br.into_pyarray(py), bi.into_pyarray(py)))
    }

    /// da/dr in the body-fixed frame [1/s^2], row-major, via forward-mode
    /// automatic differentiation of the acceleration (dual numbers).
    ///
    /// Independent of the analytical `compute_jacobian_bf`; the two must agree,
    /// which verifies the hand-coded position-partial (`s1..s6`) formulas.
    fn compute_jacobian_ad_bf<'py>(
        &self,
        r_bf: [f64; 3],
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<[f64; 9]> {
        self.check_coeff_dims(&cnm, &snm)?;
        Ok(self
            .0
            .compute_jacobian_ad_bf(r_bf, mu, &cnm.as_array(), &snm.as_array()))
    }

    /// da/dGM in the reference frame [km/s^2 per km^3/s^2], via forward-mode
    /// automatic differentiation (dual numbers) with GM as the seed.
    ///
    /// Differentiates the `compute_acceleration_rf` expressions and, when
    /// `r_origin_sph` is given (the harmonics body is not the propagation
    /// origin), the indirect term `-GM r_o / |r_o|^3` that
    /// `SphericalHarmonicsGravity.compute_acceleration` subtracts.
    /// Independent of the analytical `a / GM` partial; the two must agree.
    #[pyo3(signature = (r_bf, r_b2rf, mu, cnm, snm, r_origin_sph=None))]
    fn compute_partial_by_mu_ad_rf<'py>(
        &self,
        r_bf: [f64; 3],
        r_b2rf: PyReadonlyArray2<'py, f64>,
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
        r_origin_sph: Option<[f64; 3]>,
    ) -> PyResult<[f64; 3]> {
        self.check_coeff_dims(&cnm, &snm)?;
        let r = Self::to_mat3(&r_b2rf);
        Ok(self.0.compute_partial_by_mu_ad_rf(
            r_bf,
            &r,
            mu,
            &cnm.as_array(),
            &snm.as_array(),
            r_origin_sph,
        ))
    }

    /// da/dC_nm and da/dS_nm in the body-fixed frame [km/s^2], each of shape
    /// (3, order+1, order+1), via forward-mode automatic differentiation
    /// (dual numbers): one acceleration pass per coefficient, seeding it alone.
    ///
    /// Independent of the analytical `compute_partial_by_c_bf` /
    /// `compute_partial_by_s_bf`; the two must agree. S_n0 is left at zero,
    /// as it is there.
    fn compute_partial_by_cs_ad_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
        self.check_coeff_dims(&cnm, &snm)?;
        let (d_c, d_s) =
            self.0.compute_partial_by_cs_ad_bf(r_bf, mu, &cnm.as_array(), &snm.as_array());
        Ok((d_c.into_pyarray(py), d_s.into_pyarray(py)))
    }

    /// Pole partials in the reference frame via forward-mode automatic
    /// differentiation (dual numbers) of the whole rotated acceleration, the
    /// IAU pole rotation included: da/d(pole_ra) and da/d(pole_dec)
    /// [km/s^2 per rad], da/d(pole_pm) [km/s^2 per deg/day].
    ///
    /// The body-fixed -> reference-frame DCM is rebuilt from the pole angles as
    /// `SphericalHarmonicsGravity._get_R_b2rf_effective` builds it when the
    /// pole is estimated: `m_j2rf @ Rz(-(90+RA)) @ Rx(-(90-DEC)) @ Rz(-W)`.
    /// `w_deg` is the model's prime-meridian angle W [deg], from
    /// `SphericalHarmonicsGravity._iau_angles_deg`, taken as it is: W =
    /// W0 + PM * d_days is linear in PM, so its PM seed is dW/dPM = d_days.
    /// `r_rel_rf` is the position relative to the harmonics body in the
    /// reference frame [km]. Independent of the analytical
    /// `_compute_partial_by_pole_*`; the two must agree.
    ///
    /// Returns (a_rf, [da/dRA, da/dDEC, da/dPM]); the acceleration value lets
    /// the caller confirm this rotation is the one the model uses.
    #[pyo3(signature = (r_rel_rf, m_j2rf, ra, dec, w_deg, d_days, mu, cnm, snm))]
    fn compute_partial_by_pole_ad_rf<'py>(
        &self,
        r_rel_rf: [f64; 3],
        m_j2rf: PyReadonlyArray2<'py, f64>,
        ra: f64,
        dec: f64,
        w_deg: f64,
        d_days: f64,
        mu: f64,
        cnm: PyReadonlyArray2<'py, f64>,
        snm: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<([f64; 3], [[f64; 3]; 3])> {
        self.check_coeff_dims(&cnm, &snm)?;
        let m_j2rf = Self::to_mat3(&m_j2rf);
        Ok(self.0.compute_partial_by_pole_ad_rf(
            r_rel_rf,
            &m_j2rf,
            ra,
            dec,
            w_deg,
            d_days,
            mu,
            &cnm.as_array(),
            &snm.as_array(),
        ))
    }

    /// da/dC_nm in the body-fixed frame [km/s^2], shape (3, order+1, order+1).
    /// Returns (partials, bnm_real, bnm_imag).
    fn compute_partial_by_c_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
    ) -> (
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    ) {
        let (partials, br, bi) = self.0.compute_partial_by_c_bf(r_bf, mu);
        (
            partials.into_pyarray(py),
            br.into_pyarray(py),
            bi.into_pyarray(py),
        )
    }

    /// da/dS_nm in the body-fixed frame [km/s^2], shape (3, order+1, order+1).
    /// Returns (partials, bnm_real, bnm_imag).
    fn compute_partial_by_s_bf<'py>(
        &self,
        py: Python<'py>,
        r_bf: [f64; 3],
        mu: f64,
    ) -> (
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
    ) {
        let (partials, br, bi) = self.0.compute_partial_by_s_bf(r_bf, mu);
        (
            partials.into_pyarray(py),
            br.into_pyarray(py),
            bi.into_pyarray(py),
        )
    }
}

/// rust-only methods
impl PySphericalHarmonics {
    /// Read a 3x3 body-fixed -> reference-frame DCM into a fixed array.
    fn to_mat3(r: &PyReadonlyArray2<'_, f64>) -> [[f64; 3]; 3] {
        let v = r.as_array();
        [
            [v[[0, 0]], v[[0, 1]], v[[0, 2]]],
            [v[[1, 0]], v[[1, 1]], v[[1, 2]]],
            [v[[2, 0]], v[[2, 1]], v[[2, 2]]],
        ]
    }

    /// Validate that the coefficient matrices cover the configured order.
    fn check_coeff_dims(
        &self,
        cnm: &PyReadonlyArray2<'_, f64>,
        snm: &PyReadonlyArray2<'_, f64>,
    ) -> PyResult<()> {
        self.0
            .check_coeff_dims(&cnm.as_array(), &snm.as_array())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}