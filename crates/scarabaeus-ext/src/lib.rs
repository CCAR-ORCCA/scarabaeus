use pyo3::prelude::*;

mod trying_tests;

#[pymodule]
fn _scarabaeus(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(add, m)?)?;
    Ok(())
}