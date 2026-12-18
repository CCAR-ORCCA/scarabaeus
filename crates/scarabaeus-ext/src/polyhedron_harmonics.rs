// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

use numpy::{PyReadonlyArray2};
use pyo3::prelude::*;

use scarabaeus_core::polyhedron_harmonics::PolyhedronHarmonics;

/// Spherical harmonic coefficients of a constant-density polyhedron.
///
/// Werner's exact recursion, summed over the tetrahedra formed by each facet
/// and the origin. Exact for the polyhedron: the only approximation is the
/// polyhedron itself, plus the truncation at `n_degree`.
///
/// The mesh is validated and stored at construction; `compute` runs the
/// recursion for a given degree, reference radius and normalisation.
#[pyclass(name = "PolyhedronHarmonics")]
#[derive(Clone)]
pub struct PyPolyhedronHarmonics(pub PolyhedronHarmonics);

/// methods exposed to python
#[pymethods]
impl PyPolyhedronHarmonics {
    /// class constructor
    ///
    /// Parameters
    /// ----------
    /// vertices : (N, 3) array
    ///     Vertex coordinates in the body-fixed frame, km. Should be centred on
    ///     the body's centre of mass, or the degree-1 terms will not vanish.
    /// faces : (M, 3) array
    ///     Zero-based triangular facet indices.
    #[new]
    #[pyo3(signature = (vertices, faces))]
    pub fn __new__(
        vertices: PyReadonlyArray2<'_, f64>,
        faces: PyReadonlyArray2<'_, i64>,
    ) -> PyResult<Self> {
        let v = vertices.as_array();
        let f = faces.as_array();

        if v.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "vertices must have shape (N, 3); received ({}, {})",
                v.nrows(),
                v.ncols()
            )));
        }
        if f.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "faces must have shape (M, 3); received ({}, {})",
                f.nrows(),
                f.ncols()
            )));
        }

        let n_vertices = v.nrows();
        let vertices: Vec<[f64; 3]> = (0..n_vertices)
            .map(|i| [v[[i, 0]], v[[i, 1]], v[[i, 2]]])
            .collect();

        let faces: Vec<[i64; 3]> = (0..f.nrows())
            .map(|row| [f[[row, 0]], f[[row, 1]], f[[row, 2]]])
            .collect();

        PolyhedronHarmonics::new(vertices, &faces)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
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

    /// Spherical harmonic coefficients up to `n_degree`.
    ///
    /// The returned coefficients are **unnormalised by mass** — they carry the
    /// body's volume, so `C[0][0]` is the volume in units of `ref_radius^3` times
    /// the simplex Jacobian convention. Dividing the whole set by `C[0][0]` gives
    /// the usual convention with `C00 = 1`, which is what the Python caller does.
    ///
    /// Parameters
    /// ----------
    /// n_degree : int
    ///     Maximum degree and order to compute.
    /// ref_radius : float
    ///     Normalising radius, km.
    /// normalized : bool
    ///     Fully normalised coefficients when true, raw when false.
    ///
    /// Returns
    /// -------
    /// tuple
    ///     `(Cnm, Snm)`, each a flattened `(n_degree + 1)^2` row-major array.
    #[pyo3(signature = (n_degree, ref_radius, normalized=true))]
    fn compute(
        &self,
        n_degree: usize,
        ref_radius: f64,
        normalized: bool,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.0
            .compute(n_degree, ref_radius, normalized)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}