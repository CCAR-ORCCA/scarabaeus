// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Units
//!
//! Physical units defined in mass, length, time, and angle with base
//! units g, m, sec and rad. Named units, metric prefixes and named
//! dimensions are built at compile from ([`table`]).

/// Unit, prefix and dimension definitions
pub mod table;
pub mod names;
pub mod operations;

use std::fmt;
use std::hash::{Hash, Hasher};

pub use table::{ParsedUnit, Prefix, UnitDef, NAMED_DIMENSIONS, PREFIXES, UNITS};
pub use operations::{exact_product, exact_quotient, exact_reciprocal};

mod parse_table {
    use super::table::ParsedUnit;
    include!(concat!(env!("OUT_DIR"), "/unit_parse_table.rs"));
}
pub use parse_table::{PARSE_ORDER, PARSE_TABLE};

//============================================================================
// Parsing
//============================================================================
/// Why a unit name could not be parsed.
#[derive(Debug, Clone, PartialEq)]
pub enum ParseError {
    /// the name is empty
    Empty,
    /// the name contains an operator (`/`, `*`, `^`)
    Compound(String),
    /// no named unit ends the name
    UnknownUnit(String),
    /// the named unit does not take prefixes
    PrefixNotAllowed { unit: &'static str },
    /// the part in front of the unit is not a metric prefix
    UnknownPrefix { prefix: String },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::Empty => write!(f, "Please provide a valid unit."),
            ParseError::Compound(_) => write!(
                f,
                "Units does not currently support compound unit production. Please only \
                 request single units with optional prefixes like [mm], [kg], or [day]."
            ),
            ParseError::UnknownUnit(name) => write!(
                f,
                "The requested unit [{name}] does not exist. Please verify that you are \
                 using the correct metric unit."
            ),
            ParseError::PrefixNotAllowed { unit } => {
                write!(f, "The requested unit [{unit}] is incompatible with the given prefix.")
            }
            ParseError::UnknownPrefix { prefix } => write!(
                f,
                "The requested metric prefix [{prefix}] does not exist. Please verify that \
                 you are using the correct metric prefix."
            ),
        }
    }
}

impl std::error::Error for ParseError {}

/// Parse a unit name such as `"km"`, `"kHz"` or `"day"`.
///
/// A name is a named unit with an optional metric prefix in front of it. A
/// valid name is a single table lookup; the slower suffix search only runs to
/// explain why a name was rejected.
pub fn parse(name: &str) -> Result<&'static ParsedUnit, ParseError> {
    if name.is_empty() {
        return Err(ParseError::Empty);
    }
    if name.contains(['/', '*', '^']) {
        return Err(ParseError::Compound(name.to_string()));
    }
    if let Some(unit) = PARSE_TABLE.get(name) {
        return Ok(unit);
    }

    // not in the table: find out why, by the longest unit symbol ending the name
    let base = UNITS
        .iter()
        .filter(|u| name.ends_with(u.symbol))
        .max_by_key(|u| u.symbol.len());
    match base {
        None => Err(ParseError::UnknownUnit(name.to_string())),
        Some(u) if !u.prefixable => Err(ParseError::PrefixNotAllowed { unit: u.symbol }),
        Some(u) => Err(ParseError::UnknownPrefix {
            prefix: name[..name.len() - u.symbol.len()].to_string(),
        }),
    }
}


//============================================================================
// Dimensions
//============================================================================
/// Powers of the four base dimensions, [mass, length, time, angle].
///
/// A value type: two `Dimensions` are equal when their powers are.
#[derive(Debug, Clone, Copy)]
pub struct Dimensions {
    powers: [f64; 4],
}

impl Dimensions {
    /// Dimensions from their powers.
    pub fn new(powers: [f64; 4]) -> Self {
        Self { powers: normalize(powers) }
    }

    pub fn powers(&self) -> [f64; 4] {
        self.powers
    }

    /// The common name (`"Time"`, `"Area"`, ...) or the power relation in
    /// words. Other code compares these strings, so named ones never change.
    pub fn name(&self) -> String {
        names::dimension_name(&self.powers)
    }

    pub fn is_dimensionless(&self) -> bool {
        self.powers.iter().all(|&p| p == 0.0)
    }
}

impl PartialEq for Dimensions {
    fn eq(&self, other: &Self) -> bool {
        self.powers == other.powers
    }
}

impl Eq for Dimensions {}

impl Hash for Dimensions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for p in self.powers {
            p.to_bits().hash(state);
        }
    }
}

//============================================================================
// Unit
//============================================================================
/// A physical unit: dimensional powers and the scale of each dimension.
///
/// Powers and scales are ordered [mass, length, time, angle], in base units
/// [g, m, sec, rad]. A scale holds its power (km^2 has the scale 1e6), a
/// negative power holds the scale of its reciprocal (1/msec has the scale
/// 1e-3), and a scale of 0 marks a dimension the unit does not use.
///
/// Immutable and `Copy`. Two units are equal when their powers and scales are
/// exactly equal.
#[derive(Debug, Clone, Copy)]
pub struct Unit {
    powers: [f64; 4],
    scales: [f64; 4],
}

impl Unit {
    /// The unit of a dimensionless quantity.
    pub const UNITLESS: Unit = Unit { powers: [0.0; 4], scales: [0.0; 4] };

    /// A unit from its powers and scales. Without dimensions it is unitless,
    /// whatever the scales.
    pub fn new(powers: [f64; 4], scales: [f64; 4]) -> Self {
        let powers = normalize(powers);
        if powers.iter().all(|&p| p == 0.0) {
            return Self::UNITLESS;
        }
        Self { powers, scales: normalize(scales) }
    }

    /// The unit a name such as `"km"` or `"kHz"` stands for.
    pub fn parse(name: &str) -> Result<Self, ParseError> {
        parse(name).map(|p| Self::new(p.powers, p.scales))
    }

    pub fn powers(&self) -> [f64; 4] {
        self.powers
    }

    pub fn scales(&self) -> [f64; 4] {
        self.scales
    }

    pub fn dimensions(&self) -> Dimensions {
        Dimensions { powers: self.powers }
    }

    pub fn is_unitless(&self) -> bool {
        self.powers.iter().all(|&p| p == 0.0)
    }

    /// The written name of the unit (see [`names`]).
    pub fn name(&self) -> String {
        names::unit_name(self)
    }
}

impl PartialEq for Unit {
    fn eq(&self, other: &Self) -> bool {
        self.powers == other.powers && self.scales == other.scales
    }
}

impl Eq for Unit {}

impl Hash for Unit {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for x in self.powers.iter().chain(self.scales.iter()) {
            x.to_bits().hash(state);
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// `-0.0` becomes `0.0`, so equal values also hash equally.
#[inline]
fn normalize(mut a: [f64; 4]) -> [f64; 4] {
    for x in a.iter_mut() {
        *x += 0.0;
    }
    a
}

//============================================================================
// Errors
//============================================================================
#[derive(Debug, Clone, PartialEq)]
pub enum UnitsError {
    /// cant divide km/m
    UnitlessProduct { lhs: String, op: char, rhs: String, factor: f64 },
    /// a unitless unit times a number other than 1
    UnitlessTimesNumber { unit: String, number: f64 },
}

impl fmt::Display for UnitsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use names::fmt_g;
        match self {
            UnitsError::UnitlessProduct { lhs, op, rhs, factor } => {
                let verb = if *op == '*' { "Multiply" } else { "Divide" };
                write!(
                    f,
                    "{lhs} {op} {rhs} is unitless with a factor {}, which a Units object cannot \
                     hold. {verb} ArrayWUnits instead: the factor goes into the values.",
                    fmt_g(*factor)
                )
            }
            UnitsError::UnitlessTimesNumber { unit, number } => write!(
                f,
                "{unit} times {n} is unitless with a factor {n}, which a Units object cannot \
                 hold. Use ArrayWUnits instead: the factor goes into the values.",
                n = fmt_g(*number)
            ),
        }
    }
}

impl std::error::Error for UnitsError {}

//============================================================================
// Tests
//============================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn parsed(name: &str) -> &'static ParsedUnit {
        parse(name).unwrap_or_else(|e| panic!("{name:?} should parse: {e}"))
    }

    #[test]
    fn table_size() {
        // 19 named units + 8 prefixable units x 12 prefixes
        assert_eq!(PARSE_TABLE.len(), 19 + 8 * 12);
        assert_eq!(PARSE_ORDER.len(), PARSE_TABLE.len());
    }

    #[test]
    fn every_name_in_order_parses_to_itself() {
        for name in PARSE_ORDER {
            assert_eq!(parsed(name).symbol, name);
        }
    }

    #[test]
    fn base_and_named_units() {
        assert_eq!(parsed("g").scales, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(parsed("AU").scales, [0.0, 149597870700.0, 0.0, 0.0]);
        assert_eq!(parsed("deg").scales, [0.0, 0.0, 0.0, PI / 180.0]);
        assert_eq!(parsed("N").powers, [1.0, 1.0, -2.0, 0.0]);
        assert_eq!(parsed("unitless").scales, [0.0; 4]);
    }

    #[test]
    fn prefixes_scale_the_first_dimension() {
        assert_eq!(parsed("km").scales, [0.0, 1e3, 0.0, 0.0]);
        assert_eq!(parsed("kg").scales, [1e3, 0.0, 0.0, 0.0]);
        assert_eq!(parsed("msec").scales, [0.0, 0.0, 1e-3, 0.0]);
        assert_eq!(parsed("microsec").scales, [0.0, 0.0, 1e-6, 0.0]);
        // N: mass is its first dimension
        assert_eq!(parsed("kN").scales, [1e6, 1.0, 1.0, 0.0]);
        // mu: length is its first dimension
        assert_eq!(parsed("kmu").scales, [0.0, 1e12, 1.0, 0.0]);
    }

    #[test]
    fn prefixes_invert_on_negative_powers() {
        // kHz is 1/msec, GHz is 1/nsec
        assert_eq!(parsed("kHz").scales, [0.0, 0.0, 1e-3, 0.0]);
        assert_eq!(parsed("GHz").scales, [0.0, 0.0, 1e-9, 0.0]);
        assert_eq!(parsed("mHz").scales, [0.0, 0.0, 1e3, 0.0]);
    }

    #[test]
    fn prefixed_arcsec_uses_the_longest_suffix() {
        // previously parsed as prefix "marc" + "sec" (bug U2)
        assert_eq!(parsed("marcsec").scales, [0.0, 0.0, 0.0, PI / (180.0 * 3600.0) * 1e-3]);
        assert_eq!(parsed("marcsec").unit, UNITS.iter().position(|u| u.symbol == "arcsec").unwrap());
    }

    #[test]
    fn rejected_names() {
        assert_eq!(parse(""), Err(ParseError::Empty));
        assert!(matches!(parse("km/sec"), Err(ParseError::Compound(_))));
        assert!(matches!(parse("km^2"), Err(ParseError::Compound(_))));
        assert_eq!(parse("foo"), Err(ParseError::UnknownUnit("foo".into())));
        assert_eq!(parse("KM"), Err(ParseError::UnknownUnit("KM".into())));
        assert_eq!(parse("kday"), Err(ParseError::PrefixNotAllowed { unit: "day" }));
        assert_eq!(parse("mpix"), Err(ParseError::PrefixNotAllowed { unit: "pix" }));
        // previously accepted as unitless (bug U8)
        assert_eq!(parse("kunitless"), Err(ParseError::PrefixNotAllowed { unit: "unitless" }));
        assert_eq!(parse("xkm"), Err(ParseError::UnknownPrefix { prefix: "xk".into() }));
        assert_eq!(parse(" km"), Err(ParseError::UnknownPrefix { prefix: " k".into() }));
    }
}