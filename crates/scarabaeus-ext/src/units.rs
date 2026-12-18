// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Python bindings for [`scarabaeus_core::units`].
//!
//! `Units` and `Dimensions` as immutable (frozen) Python classes.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::OnceLock;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{
    PyDeprecationWarning, PyKeyError, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyModule, PyString, PyTuple, PyType};

use scarabaeus_core::units::{
    exact_reciprocal, Dimensions, Unit, UnitsError, PARSE_ORDER,
};

pyo3::create_exception!(
    rust,
    UnitlessFactorError,
    PyValueError,
    "Unitless result for non unitless operation."
);

/// pickling
type Reduced<'py> = (Bound<'py, PyAny>, (Vec<f64>, Vec<f64>));

fn units_err(e: UnitsError) -> PyErr {
    UnitlessFactorError::new_err(e.to_string())
}

//============================================================================
// numpy helpers
//============================================================================
fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    NUMPY
        .get_or_try_init(py, || PyModule::import(py, "numpy").map(Bound::unbind))
        .map(|m| m.bind(py))
}

/// `repr(type(obj))`, e.g. `<class 'str'>`, as the Python messages print it.
fn type_repr(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .repr()
        .map(|r| r.to_string())
        .unwrap_or_else(|_| "<unknown type>".into())
}

fn is_ndarray(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(&numpy(obj.py())?.getattr("ndarray")?)
}

/// `int` or `float` (and their subclasses: `bool`, `numpy.float64`), as the
/// Python implementation's `isinstance(other, (int, float))` checks.
fn is_number(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>()
}

/// read-only numpy array of four values: int64 when `whole_as_int` and
/// every value is whole, float64 otherwise.
fn readonly_array<'py>(
    py: Python<'py>,
    values: &[f64; 4],
    whole_as_int: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    let arr = if whole_as_int && values.iter().all(|v| v.fract() == 0.0) {
        np.call_method1("array", (values.map(|v| v as i64).to_vec(),))?
    } else {
        np.call_method1("array", (values.to_vec(), "float64"))?
    };
    arr.getattr("flags")?.setattr("writeable", false)?;
    Ok(arr)
}

/// A whole number as a Python int, anything else as a float.
fn py_number<'py>(py: Python<'py>, x: f64) -> PyResult<Bound<'py, PyAny>> {
    if x.fract() == 0.0 && x.abs() < 9.0e15 {
        Ok(PyInt::new(py, x as i64).into_any())
    } else {
        Ok(PyFloat::new(py, x).into_any())
    }
}

/// Four numbers from an array-like, as numpy reads it. `Err(None)` when the
/// elements are not numeric, `Err(Some(shape))` when it is not shaped (4,).
fn four_numbers(obj: &Bound<'_, PyAny>) -> PyResult<Result<[f64; 4], Option<String>>> {
    let np = numpy(obj.py())?;
    let arr = np.call_method1("asarray", (obj,))?;
    let numeric: bool = np
        .call_method1("issubdtype", (arr.getattr("dtype")?, np.getattr("number")?))?
        .extract()?;
    if !numeric {
        return Ok(Err(None));
    }
    let shape = arr.getattr("shape")?;
    if shape.extract::<Vec<usize>>()? != [4] {
        return Ok(Err(Some(shape.repr()?.to_string())));
    }
    let values: Vec<f64> = arr.call_method1("astype", ("float64",))?.call_method0("tolist")?.extract()?;
    Ok(Ok([values[0], values[1], values[2], values[3]]))
}

/// Dimensional powers from a list, tuple or numpy array, validated as
/// `Dimensions(...)` validates them.
fn powers_from(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 4]> {
    if !(obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() || is_ndarray(obj)?) {
        return Err(PyTypeError::new_err(format!(
            "Argument [dim_pwrs] must be of type list, tuple or np.array. Received: {}.",
            type_repr(obj)
        )));
    }
    match four_numbers(obj)? {
        Ok(p) => Ok(p),
        Err(None) => Err(PyTypeError::new_err(
            "The elements in the input powers must be numeric (int or float).",
        )),
        Err(Some(shape)) => Err(PyValueError::new_err(format!(
            "Argument [dim_pwrs] must be a 1x4 array. Received shape of [{shape}]"
        ))),
    }
}

//============================================================================
// Shared named units
//============================================================================
struct Registry {
    by_name: HashMap<&'static str, Py<PyUnits>>,
    by_unit: HashMap<Unit, Py<PyUnits>>,
}

fn registry(py: Python<'_>) -> PyResult<&Registry> {
    static REGISTRY: PyOnceLock<Registry> = PyOnceLock::new();
    REGISTRY.get_or_try_init(py, || {
        let mut by_name = HashMap::new();
        let mut by_unit: HashMap<Unit, Py<PyUnits>> = HashMap::new();
        for name in PARSE_ORDER {
            let unit = Unit::parse(name).expect("every table name parses");
            let obj = match by_unit.get(&unit) {
                Some(obj) => obj.clone_ref(py),
                None => {
                    let obj = Py::new(py, PyUnits::from_unit(unit))?;
                    by_unit.insert(unit, obj.clone_ref(py));
                    obj
                }
            };
            by_name.insert(name, obj);
        }
        Ok::<_, PyErr>(Registry { by_name, by_unit })
    })
}

/// A unit as a Python object: the shared instance when it is a named unit.
fn wrap(py: Python<'_>, unit: Unit) -> PyResult<Bound<'_, PyAny>> {
    if let Some(obj) = registry(py)?.by_unit.get(&unit) {
        return Ok(obj.bind(py).clone().into_any());
    }
    Ok(Bound::new(py, PyUnits::from_unit(unit))?.into_any())
}

/// The shared instance for a unit name, or the parse error as `ValueError`.
fn lookup<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Some(obj) = registry(py)?.by_name.get(name) {
        return Ok(obj.bind(py).clone().into_any());
    }
    match Unit::parse(name) {
        Ok(unit) => wrap(py, unit),
        Err(e) => Err(PyValueError::new_err(e.to_string())),
    }
}

//============================================================================
// Dimensions
//============================================================================
/// Defines relationships between fundamental physical quantities.
///
/// The power relations to the four base dimensions, [Mass, Length, Time,
/// Angle]. For example, force is ``Dimensions([1, 1, -2, 0])``: mass times
/// length per square time.
///
/// Immutable. Two Dimensions are equal when their powers are equal.
///
/// Parameters
/// ----------
/// dim_pwrs : list, tuple or numpy.ndarray
///     The four powers, [Mass, Length, Time, Angle].
#[pyclass(name = "Dimensions", module = "scarabaeus.rust", frozen)]
#[derive(Clone)]
pub struct PyDimensions(pub Dimensions);

#[pymethods]
impl PyDimensions {
    #[new]
    fn new(dim_pwrs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(Dimensions::new(powers_from(dim_pwrs)?)))
    }

    /// The four powers as a read-only array (int64 when all are whole).
    #[getter]
    fn powers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        readonly_array(py, &self.0.powers(), true)
    }

    /// The common name of the dimension (e.g. ``Area``, ``Force``) or its
    /// power relation in words (e.g. ``Length per Time``).
    #[getter]
    fn name(&self) -> String {
        self.0.name()
    }

    fn __repr__(&self) -> String {
        self.0.name()
    }

    fn __str__(&self) -> String {
        self.0.name()
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let equal = match other.cast::<PyDimensions>() {
            Ok(o) => self.0 == o.get().0,
            Err(_) => false,
        };
        Ok(match op {
            CompareOp::Eq => equal.into_pyobject(py)?.to_owned().into_any().unbind(),
            CompareOp::Ne => (!equal).into_pyobject(py)?.to_owned().into_any().unbind(),
            _ => py.NotImplemented(),
        })
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.0.hash(&mut h);
        h.finish()
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyType>, (Vec<f64>,))> {
        Ok((slf.get_type(), (slf.get().0.powers().to_vec(),)))
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }
}

//============================================================================
// Units
//============================================================================
/// Defines measurements as defined by the International System of Units.
///
/// Four base units are adopted: gram (mass), meter (length), second (time)
/// and radian (angle). Units are immutable; every named unit (``km``,
/// ``kHz``, ``N``, ...) exists once and can be imported by name::
///
///     import scarabaeus.units as u
///     velocity_units = u.km / u.sec
///
/// Parameters
/// ----------
/// dimensions : Dimensions, list, tuple or numpy.ndarray
///     The physical dimensions of the unit, or their four powers
///     [Mass, Length, Time, Angle].
/// scales : list or numpy.ndarray
///     The four scales relating each dimension to its base unit. For example,
///     a kilogram has the scales ``[1e3, 0, 0, 0]``.
#[pyclass(name = "Units", module = "scarabaeus.rust", frozen)]
pub struct PyUnits {
    pub unit: Unit,
    name: OnceLock<String>,
}

impl PyUnits {
    pub fn from_unit(unit: Unit) -> Self {
        Self { unit, name: OnceLock::new() }
    }

    fn name_str(&self) -> &str {
        self.name.get_or_init(|| self.unit.name())
    }

    /// `self * other` for every operand type the Python class accepted.
    fn mul_any<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.get();

        // Unit object * Unit object
        if let Ok(o) = other.cast::<PyUnits>() {
            return wrap(py, me.unit.mul(&o.get().unit).map_err(units_err)?);
        }

        // Unit object * float or int: the value becomes part of the unit's size
        if is_number(other) {
            let n: f64 = other.extract()?;
            if n != 0.0 {
                return wrap(py, me.unit.times_number(n).map_err(units_err)?);
            }
            // multiplying by 0 -> return 0
            return Ok(PyFloat::new(py, 0.0).into_any());
        }

        // Unit object * np.array or list: element by element, as an array
        if other.is_instance_of::<PyList>() || is_ndarray(other)? {
            let np = numpy(py)?;
            let arr = np.call_method1("array", (other,))?;
            let results = PyList::empty(py);
            for element in arr.call_method0("flatten")?.try_iter()? {
                results.append(Self::mul_any(slf, &element?)?)?;
            }
            return np.call_method1("reshape", (results, arr.getattr("shape")?));
        }

        Err(PyTypeError::new_err(format!(
            "Unit objects do not support multiplication by objects of type {}",
            type_repr(other)
        )))
    }
}

#[pymethods]
impl PyUnits {
    #[new]
    #[pyo3(signature = (dimensions=None, scales=None))]
    fn new(dimensions: Option<&Bound<'_, PyAny>>, scales: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        // powers: a Dimensions object or the powers themselves
        let powers = match dimensions {
            None if scales.is_none() => return Ok(Self::from_unit(Unit::UNITLESS)),
            None => {
                return Err(PyTypeError::new_err(
                    "Argument [dimensions] must be a Dimensions object or a list/array of 4 \
                     powers. Received: <class 'NoneType'>.",
                ));
            }
            Some(d) => match d.cast::<PyDimensions>() {
                Ok(d) => d.get().0.powers(),
                Err(_) => {
                    if d.is_instance_of::<PyList>() || d.is_instance_of::<PyTuple>() || is_ndarray(d)? {
                        powers_from(d)?
                    } else {
                        return Err(PyTypeError::new_err(format!(
                            "Argument [dimensions] must be a Dimensions object or a list/array \
                             of 4 powers. Received: {}.",
                            type_repr(d)
                        )));
                    }
                }
            },
        };

        // no dimensions -> unitless, whatever the scales
        if powers.iter().all(|&p| p == 0.0) {
            return Ok(Self::from_unit(Unit::UNITLESS));
        }

        // scales: a list or numpy array of four numbers
        let Some(scales) = scales else {
            return Err(PyTypeError::new_err(
                "Argument [scales] must be an object of type np.ndarray or list. \
                 Received: <class 'NoneType'>.",
            ));
        };
        if !(scales.is_instance_of::<PyList>() || is_ndarray(scales)?) {
            return Err(PyTypeError::new_err(format!(
                "Argument [scales] must be an object of type np.ndarray or list. Received: {}.",
                type_repr(scales)
            )));
        }
        let scales = match four_numbers(scales)? {
            Ok(s) => s,
            Err(None) => {
                return Err(PyTypeError::new_err(
                    "The elements in the input scales must be numerical values.",
                ));
            }
            Err(Some(shape)) => {
                return Err(PyValueError::new_err(format!(
                    "Argument [scales] must have 4 elements. Received shape of [{shape}]"
                )));
            }
        };
        Ok(Self::from_unit(Unit::new(powers, scales)))
    }

    #[classattr]
    #[allow(non_snake_case)]
    fn UnitlessFactorError(py: Python<'_>) -> Py<PyType> {
        py.get_type::<UnitlessFactorError>().unbind()
    }

    //------------------------------------------------------------------------
    // properties
    //------------------------------------------------------------------------
    /// The written name of the unit.
    #[getter]
    fn name(&self) -> &str {
        self.name_str()
    }

    /// The physical dimensions of the unit.
    #[getter]
    fn dimensions(&self) -> PyDimensions {
        PyDimensions(self.unit.dimensions())
    }

    /// The four scales relating each dimension to its base unit (read-only).
    #[getter]
    fn scales<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        readonly_array(py, &self.unit.scales(), false)
    }

    /// ``True`` if the unit is unitless, otherwise ``False``.
    #[getter]
    fn unitless(&self) -> bool {
        self.unit.is_unitless()
    }

    //------------------------------------------------------------------------
    // construction and serialisation
    //------------------------------------------------------------------------
    /// Returns the unit or units described by the given name(s).
    ///
    /// .. deprecated::
    ///     Import units by name instead: ``import scarabaeus.units as u;
    ///     u.km``, or ``from scarabaeus.units import km``.
    ///
    /// A ``list[str]`` returns a tuple with one unit per name; a single name
    /// returns a single unit. The set strings ``'base'``, ``'common'``,
    /// ``'time set'``, ``'length set'`` and ``'angular set'`` return several
    /// units at once.
    #[classmethod]
    fn get_units<'py>(_cls: &Bound<'py, PyType>, unit_str: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = unit_str.py();
        PyErr::warn(
            py,
            &py.get_type::<PyDeprecationWarning>(),
            c"Units.get_units() is deprecated: import units by name instead, e.g. \
              `import scarabaeus.units as u; u.km` or `from scarabaeus.units import km`.",
            1,
        )?;

        // a single name gives the unit itself
        if let Ok(s) = unit_str.cast::<PyString>() {
            return lookup(py, s.to_str()?);
        }

        // otherwise an iterable of names gives a tuple of units (one name: the unit itself)
        let mut names: Vec<String> = Vec::new();
        for item in unit_str.try_iter()? {
            names.push(item?.extract::<String>()?);
        }

        let units: Vec<Bound<'_, PyAny>> = names.iter().map(|n: &String| lookup(py, n)).collect::<PyResult<Vec<_>>>()?;
        match units.len() {
            0 => Err(PyValueError::new_err("Please provide at least one unit.")),
            1 => Ok(units.into_iter().next().unwrap()),
            _ => Ok(PyTuple::new(py, units)?.into_any()),
        }
    }

    /// Serialize to a JSON-friendly dict of ``powers``, ``scales`` and ``name``.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let powers = self
            .unit
            .powers()
            .iter()
            .map(|&p| py_number(py, p))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("powers", powers)?;
        d.set_item("scales", self.unit.scales().to_vec())?;
        d.set_item("name", self.name_str())?;
        Ok(d)
    }

    /// Reconstruct a unit from a dict produced by :meth:`to_dict`.
    #[classmethod]
    fn from_dict<'py>(cls: &Bound<'py, PyType>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        let get = |key: &str| {
            data.get_item(key)
                .map_err(|_| PyKeyError::new_err(key.to_string()))
        };
        let powers: Vec<f64> = get("powers")?.extract()?;
        let scales: Vec<f64> = get("scales")?.extract()?;
        if powers.len() != 4 || scales.len() != 4 {
            return Err(PyValueError::new_err("powers and scales must have 4 elements each"));
        }
        wrap(
            py,
            Unit::new(
                [powers[0], powers[1], powers[2], powers[3]],
                [scales[0], scales[1], scales[2], scales[3]],
            ),
        )
    }

    /// Every named unit, name -> shared instance (used by ``scarabaeus.units``).
    #[staticmethod]
    fn _named_units(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let reg = registry(py)?;
        let d = PyDict::new(py);
        for name in PARSE_ORDER {
            d.set_item(name, reg.by_name[name].bind(py))?;
        }
        Ok(d)
    }

    //------------------------------------------------------------------------
    // arithmetic
    //------------------------------------------------------------------------
    /// Product (``sign`` = 1) or quotient (``sign`` = -1) of two units, and
    /// the factor the values must be multiplied by (1 unless unitless).
    fn _combine<'py>(&self, other: PyRef<'py, PyUnits>, sign: f64) -> PyResult<(Bound<'py, PyAny>, f64)> {
        let (unit, factor) = self.unit.combine(&other.unit, sign);
        Ok((wrap(other.py(), unit)?, factor))
    }

    fn __mul__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Self::mul_any(slf, other)
    }

    fn __rmul__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Self::mul_any(slf, other)
    }

    fn __truediv__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.get();

        // Unit object / Unit object
        if let Ok(o) = other.cast::<PyUnits>() {
            return wrap(py, me.unit.div(&o.get().unit).map_err(units_err)?);
        }

        // Unit object / float or int: times the reciprocal, exact for a power of ten
        if is_number(other) {
            let n: f64 = other.extract()?;
            if n == 0.0 {
                return Err(PyZeroDivisionError::new_err("float division by zero"));
            }
            let reciprocal = PyFloat::new(py, exact_reciprocal(n));
            return Self::mul_any(slf, reciprocal.as_any());
        }

        Err(PyTypeError::new_err(format!(
            "Unit objects do not support division by objects of type {}",
            type_repr(other)
        )))
    }

    fn __rtruediv__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();

        // float or int / Unit object: the reciprocal unit times the number
        if is_number(other) {
            let reciprocal = Bound::new(py, Self::from_unit(slf.get().unit.pow(-1.0)))?;
            return Self::mul_any(&reciprocal, other);
        }

        // np.array or list of Unit objects / Unit object
        let is_list = other.is_instance_of::<PyList>();
        if is_list || is_ndarray(other)? {
            let results = PyList::empty(py);
            for element in other.try_iter()? {
                let element = element?;
                if !(element.cast::<PyUnits>().is_ok() || is_number(&element)) {
                    return Err(PyTypeError::new_err(
                        "All elements of division array-like must be of type Unit, float, or int.",
                    ));
                }
                results.append(element.div(slf)?)?;
            }
            return if is_list {
                Ok(results.into_any())
            } else {
                numpy(py)?.call_method1("array", (results,))
            };
        }

        Err(PyTypeError::new_err(format!(
            "Unit objects do not support reverse order division by objects of type {}",
            type_repr(other)
        )))
    }

    fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        _modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if is_number(other) {
            let e: f64 = other.extract()?;
            return wrap(slf.py(), slf.get().unit.pow(e));
        }
        Err(PyTypeError::new_err(format!(
            "Exponentiation of Unit objects is only supported for int or float. Received \
             exponentiation request with object of type: {}",
            type_repr(other)
        )))
    }

    /// The square root of the unit (equivalent to ``unit ** 0.5``).
    fn sqrt<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        wrap(slf.py(), slf.get().unit.pow(0.5))
    }

    //------------------------------------------------------------------------
    // comparison, hashing, printing, copying
    //------------------------------------------------------------------------
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let equal = match other.cast::<PyUnits>() {
            Ok(o) => self.unit == o.get().unit,
            Err(_) => false,
        };
        Ok(match op {
            CompareOp::Eq => equal.into_pyobject(py)?.to_owned().into_any().unbind(),
            CompareOp::Ne => (!equal).into_pyobject(py)?.to_owned().into_any().unbind(),
            _ => py.NotImplemented(),
        })
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.unit.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> &str {
        self.name_str()
    }

    fn __str__(&self) -> &str {
        self.name_str()
    }

    /// Pickle by value; unpickling a named unit gives back the shared instance.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let unit = slf.get().unit;
        Ok((
            slf.get_type().getattr("_from_parts")?,
            (unit.powers().to_vec(), unit.scales().to_vec()),
        ))
    }

    /// A unit from its powers and scales, without validation (used by pickle).
    #[staticmethod]
    fn _from_parts(py: Python<'_>, powers: [f64; 4], scales: [f64; 4]) -> PyResult<Bound<'_, PyAny>> {
        wrap(py, Unit::new(powers, scales))
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }
}