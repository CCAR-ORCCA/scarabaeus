// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use scarabaeus_core::polyhedron_gravity::PolyhedronGravity;

//============================================================================
// Polyhedron Gravity Core
//============================================================================
/// Exterior gravity of a constant-density polyhedron.
///
/// Evaluates the potential, acceleration, gravity-gradient matrix and
/// Laplacian of a homogeneous polyhedral body by the closed-form surface and
/// line integrals of Werner & Scheeres (1997), summing one solid-angle term
/// per triangular facet and one line term per edge:
///
/// ```text
/// U       =  0.5 G rho (sum_e r_e . E_e r_e L_e  -  sum_f r_f . F_f r_f w_f)
/// grad U  = -G rho (sum_e E_e r_e L_e)  +  G rho (sum_f F_f r_f w_f)
/// grad2 U =  G rho (sum_e E_e L_e)      -  G rho (sum_f F_f w_f)
/// lap U   = -G rho sum_f w_f
/// ```
///
/// The facet dyads `F_f`, the edge dyads `E_e` and the mesh topology are
/// fixed by the shape, so they are built once here; only the per-evaluation
/// solid angles `w_f` and edge factors `L_e` depend on the field point.
///
/// The Laplacian doubles as a containment test: `sum_f w_f` is zero outside
/// the body and `4 pi` inside it (so `lap U` is Poisson's `-4 pi G rho`),
/// which is what makes the exterior series exact rather than truncated the
/// way a spherical-harmonic expansion is.
///
/// The gravitational constant is supplied by the caller (Scarabaeus passes
/// `Constants.G`), so this kernel stays purely geometric.

#[pyclass(name = "PolyhedronGravityCore")]
#[derive(Clone)]
pub struct PyPolyhedronGravity(pub PolyhedronGravity);

/// methods exposed to python
#[pymethods]
impl PyPolyhedronGravity {
    /// class constructor
    ///
    /// Builds the facet normals, the edge list and the geometry-only dyads.
    #[new]
    #[pyo3(signature = (vertices, faces, density, gravitational_constant))]
    pub fn __new__(
        vertices: PyReadonlyArray2<'_, f64>,
        faces: PyReadonlyArray2<'_, i64>,
        density: f64,
        gravitational_constant: f64,
    ) -> PyResult<Self> {
        let v = vertices.as_array();
        let f = faces.as_array();

        if v.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "vertices must have shape (N, 3); received (
                {}, {})",
                v.nrows(),
                v.ncols()
            )));
        }
        if f.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "faces must have shape (M, 3) — every facet is a triangle; received ({}, {})",
                f.nrows(),
                f.ncols()
            )));
        }

        let n_vertices = v.nrows();
        let vertices: Vec<[f64; 3]> = (0..n_vertices)
            .map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]])
            .collect();

        let faces: Vec<[i64; 3]> = (0..f.nrows())
            .map(|i| [f[[i, 0]], f[[i, 1]], f[[i, 2]]])
            .collect();

        PolyhedronGravity::new(vertices, &faces, density, gravitational_constant)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// overloaded print method
    fn __repr__(&self) -> String {
        format!(
            "PolyhedronGravityCore | vertices: {} | facets: {} | edges: {} | rho: {:e} kg/km^3",
            self.0.n_vertices(),
            self.0.n_facets(),
            self.0.n_edges(),
            self.0.density()
        )
    }

    /// shallow/deep copy support so owning Python objects stay copyable
    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Number of vertices in the mesh.
    #[getter]
    fn n_vertices(&self) -> usize {
        self.0.n_vertices()
    }

    /// Number of triangular facets in the mesh.
    #[getter]
    fn n_facets(&self) -> usize {
        self.0.n_facets()
    }

    /// Number of unique edges in the mesh.
    #[getter]
    fn n_edges(&self) -> usize {
        self.0.n_edges()
    }

    /// Bulk density in kg/km^3.
    #[getter]
    fn density(&self) -> f64 {
        self.0.density()
    }

    #[setter]
    fn set_density(&mut self, density: f64) {
        self.0.set_density(density);
    }

    /// Enclosed volume in km^3, by the divergence theorem over the facets.
    ///
    /// Signed: a mesh wound inwards returns a negative volume, which is the
    /// cheapest way to catch a flipped facet convention.
    fn volume(&self) -> f64 {
        self.0.volume()
    }

    /// Total mass in kg, `density * volume`.
    fn mass(&self) -> f64 {
        self.0.mass()
    }

    /// Centre of mass in the mesh's own frame, km.
    ///
    /// Decomposes the body into tetrahedra on the origin — one per facet — and
    /// takes the signed-volume-weighted mean of their centroids. Uniform
    /// density, so this is the centroid.
    ///
    /// Worth checking on any shape model: a mesh whose centroid is not at the
    /// origin carries a dipole term, so the field it produces will not match a
    /// point mass placed at the origin no matter how far away you go.
    fn center_of_mass(&self) -> [f64; 3] {
        self.0.center_of_mass()
    }

    /// Outward unit normal of each facet, flattened row-major (M x 3).
    fn face_normals(&self) -> Vec<f64> {
        self.0.face_normals()
    }

    /// Potential, acceleration, gravity gradient and Laplacian at one point.
    ///
    /// Parameters
    /// ----------
    /// position : (3,) array
    ///     Field point in the body-fixed frame, km.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     `(U, grad_U, grad2_U, laplacian, omega)` with `U` in km^2/s^2,
    ///     `grad_U` in km/s^2 (3 entries), `grad2_U` in 1/s^2 (9 entries,
    ///     row-major), `laplacian` in 1/s^2, and `omega` the summed signed
    ///     solid angle in steradians (0 outside the body, 4 pi inside).
    #[pyo3(signature = (position))]
    fn compute(
        &self,
        position: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<(f64, [f64; 3], [f64; 9], f64, f64)> {
        let p = position.as_array();
        if p.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "position must have 3 entries; received {}",
                p.len()
            )));
        }
        let field_point = [p[0], p[1], p[2]];

        Ok(self.0.compute(&field_point))
    }

    /// Gravitational potential at one point, km^2/s^2.
    #[pyo3(signature = (position))]
    fn compute_potential(&self, position: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.compute(position)?.0)
    }

    /// Gravitational acceleration at one point, km/s^2.
    #[pyo3(signature = (position))]
    fn compute_acceleration(
        &self,
        position: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<[f64; 3]> {
        Ok(self.compute(position)?.1)
    }

    /// Gravity-gradient matrix at one point, 1/s^2, flattened row-major.
    #[pyo3(signature = (position))]
    fn compute_jacobian(&self, position: PyReadonlyArray1<'_, f64>) -> PyResult<[f64; 9]> {
        Ok(self.compute(position)?.2)
    }

    /// Summed signed solid angle in steradians: 0 outside, 4 pi inside.
    ///
    /// Cheaper than a ray cast and exact for a closed mesh, so it is the
    /// natural containment test for a shape model.
    #[pyo3(signature = (position))]
    fn solid_angle(&self, position: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.compute(position)?.4)
    }

    /// True when the field point lies inside the body.
    ///
    /// Uses the solid angle: it is `4 pi` strictly inside and `0` strictly
    /// outside, so half of `4 pi` separates the two without ambiguity.
    #[pyo3(signature = (position))]
    fn contains(&self, position: PyReadonlyArray1<'_, f64>) -> PyResult<bool> {
        let omega = self.compute(position)?.4;
        Ok(omega.abs() > std::f64::consts::PI * 2.0)
    }

    /// Signed solid angle each facet subtends at a field point, steradians.
    ///
    /// Exposed for validation: the per-facet angles are what the surface sum
    /// is built from, and they can be checked one at a time against a closed
    /// form without going through the whole potential.
    #[pyo3(signature = (position))]
    fn facet_solid_angles(
        &self,
        position: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        let p = position.as_array();
        if p.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "position must have 3 entries; received {}",
                p.len()
            )));
        }
        let field_point = [p[0], p[1], p[2]];
        Ok(self.0.facet_solid_angles(&field_point))
    }

    /// Per-facet solid angles by the reference implementation's recursion.
    ///
    /// Exposed only to check the port against its source; production sums use
    /// [`Self::facet_solid_angles`], which is the same angle evaluated in a
    /// form that survives the far field.
    #[pyo3(signature = (position))]
    fn facet_solid_angles_recursion(
        &self,
        position: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        let p = position.as_array();
        if p.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "position must have 3 entries; received {}",
                p.len()
            )));
        }
        let field_point = [p[0], p[1], p[2]];
        Ok(self.0.facet_solid_angles_recursion(&field_point))
    }

    /// Accelerations for many field points, flattened row-major (N x 3).
    ///
    /// One call per trajectory sample amortises the Python boundary, which
    /// dominates when a shape model is sampled over a grid or an arc.
    #[pyo3(signature = (positions))]
    fn compute_acceleration_batch(
        &self,
        positions: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        let p = positions.as_array();
        if p.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "positions must have shape (N, 3); received ({}, {})",
                p.nrows(),
                p.ncols()
            )));
        }

        let field_points: Vec<[f64; 3]> = (0..p.nrows())
            .map(|i| [p[[i, 0]], p[[i, 1]], p[[i, 2]]])
            .collect();
        Ok(self.0.compute_acceleration_batch(&field_points))
    }

    /// The gravitational constant this core was built with, km^3 kg^-1 s^-2.
    #[getter]
    fn gravitational_constant(&self) -> f64 {
        self.0.gravitational_constant()
    }
}