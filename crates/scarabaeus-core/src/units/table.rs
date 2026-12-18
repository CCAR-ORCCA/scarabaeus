// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

// Unit definitions.

//============================================================================
// Prefixes
//============================================================================
/// A metric prefix.
#[derive(Debug)]
pub struct Prefix {
    pub symbol:    &'static str,
    pub factor:    f64,
    pub long_name: &'static str,
}

/// Metric prefixes, in the order the Python implementation lists them.
pub const PREFIXES: [Prefix; 12] = [
    Prefix { symbol: "T",     factor: 1e12,  long_name: "tera"  },
    Prefix { symbol: "G",     factor: 1e9,   long_name: "giga"  },
    Prefix { symbol: "M",     factor: 1e6,   long_name: "mega"  },
    Prefix { symbol: "k",     factor: 1e3,   long_name: "kilo"  },
    Prefix { symbol: "h",     factor: 1e2,   long_name: "hecto" },
    Prefix { symbol: "da",    factor: 1e1,   long_name: "deca"  },
    Prefix { symbol: "d",     factor: 1e-1,  long_name: "deci"  },
    Prefix { symbol: "c",     factor: 1e-2,  long_name: "centi" },
    Prefix { symbol: "m",     factor: 1e-3,  long_name: "milli" },
    Prefix { symbol: "micro", factor: 1e-6,  long_name: "micro" },
    Prefix { symbol: "n",     factor: 1e-9,  long_name: "nano"  },
    Prefix { symbol: "pico",  factor: 1e-12, long_name: "pico"  },
];

//============================================================================
// Named units
//============================================================================
/// A named unit: a base unit or a unit with a special scale relation.
#[derive(Debug)]
pub struct UnitDef {
    pub symbol:     &'static str,
    pub long_name:  &'static str,
    pub powers:     [f64; 4],
    pub scales:     [f64; 4],
    /// whether a metric prefix may be put in front of the symbol
    pub prefixable: bool,
}

/// Every named unit, base units first, in the order the Python implementation
/// lists them.
pub const UNITS: [UnitDef; 18] = [
    // base units
    UnitDef { symbol: "g",        long_name: "gram",                    powers: [1.0, 0.0, 0.0, 0.0],  scales: [1.0, 0.0, 0.0, 0.0],                prefixable: true  },
    UnitDef { symbol: "m",        long_name: "meter",                   powers: [0.0, 1.0, 0.0, 0.0],  scales: [0.0, 1.0, 0.0, 0.0],                prefixable: true  },
    UnitDef { symbol: "sec",      long_name: "second",                  powers: [0.0, 0.0, 1.0, 0.0],  scales: [0.0, 0.0, 1.0, 0.0],                prefixable: true  },
    UnitDef { symbol: "rad",      long_name: "radian",                  powers: [0.0, 0.0, 0.0, 1.0],  scales: [0.0, 0.0, 0.0, 1.0],                prefixable: true  },
    UnitDef { symbol: "unitless", long_name: "unitless",                powers: [0.0, 0.0, 0.0, 0.0],  scales: [0.0, 0.0, 0.0, 0.0],                prefixable: false },
    // length
    UnitDef { symbol: "lsec",     long_name: "light-second",            powers: [0.0, 1.0, 0.0, 0.0],  scales: [0.0, 299792458.0, 0.0, 0.0],        prefixable: false },
    UnitDef { symbol: "lmin",     long_name: "light-minute",            powers: [0.0, 1.0, 0.0, 0.0],  scales: [0.0, 17987547480.0, 0.0, 0.0],      prefixable: false },
    UnitDef { symbol: "LD",       long_name: "lunar distance",          powers: [0.0, 1.0, 0.0, 0.0],  scales: [0.0, 384400000.0, 0.0, 0.0],        prefixable: false },
    UnitDef { symbol: "AU",       long_name: "astronomical unit",       powers: [0.0, 1.0, 0.0, 0.0],  scales: [0.0, 149597870700.0, 0.0, 0.0],     prefixable: false },
    // time
    UnitDef { symbol: "min",      long_name: "minute",                  powers: [0.0, 0.0, 1.0, 0.0],  scales: [0.0, 0.0, 60.0, 0.0],               prefixable: false },
    UnitDef { symbol: "hr",       long_name: "hour",                    powers: [0.0, 0.0, 1.0, 0.0],  scales: [0.0, 0.0, 3600.0, 0.0],             prefixable: false },
    UnitDef { symbol: "day",      long_name: "day",                     powers: [0.0, 0.0, 1.0, 0.0],  scales: [0.0, 0.0, 86400.0, 0.0],            prefixable: false },
    UnitDef { symbol: "Hz",       long_name: "hertz",                   powers: [0.0, 0.0, -1.0, 0.0], scales: [0.0, 0.0, 1.0, 0.0],                prefixable: true  },
    // angle
    UnitDef { symbol: "deg",      long_name: "degree",                  powers: [0.0, 0.0, 0.0, 1.0],  scales: [0.0, 0.0, 0.0, std::f64::consts::PI / 180.0],            prefixable: false },
    UnitDef { symbol: "arcsec",   long_name: "arcsecond",               powers: [0.0, 0.0, 0.0, 1.0],  scales: [0.0, 0.0, 0.0, std::f64::consts::PI / (180.0 * 3600.0)], prefixable: true  },
    UnitDef { symbol: "arcmin",   long_name: "arcminute",               powers: [0.0, 0.0, 0.0, 1.0],  scales: [0.0, 0.0, 0.0, std::f64::consts::PI / (60.0 * 180.0)],   prefixable: false },
    // compound
    UnitDef { symbol: "N",        long_name: "newton",                  powers: [1.0, 1.0, -2.0, 0.0], scales: [1e3, 1.0, 1.0, 0.0],                prefixable: true  },
    // dimensionless
    UnitDef { symbol: "pix",      long_name: "pixel",                   powers: [0.0, 0.0, 0.0, 0.0],  scales: [0.0, 0.0, 0.0, 0.0],                prefixable: false },
];

//============================================================================
// Named dimensions
//============================================================================
/// Names of the four base dimensions, in powers/scales order.
pub const BASE_DIMENSION_NAMES: [&str; 4] = ["Mass", "Length", "Time", "Angle"];

/// Symbols of the four base units, in powers/scales order.
pub const BASE_UNIT_SYMBOLS: [&str; 4] = ["g", "m", "sec", "rad"];

/// Named dimension combinations. Other code compares these strings (e.g.
/// `"Time"`, `"Length"`, `"Dimensionless"`), so they must not change.
pub const NAMED_DIMENSIONS: [(&str, [f64; 4]); 14] = [
    ("Mass",                      [1.0, 0.0, 0.0, 0.0]),
    ("Length",                    [0.0, 1.0, 0.0, 0.0]),
    ("Time",                      [0.0, 0.0, 1.0, 0.0]),
    ("Angle",                     [0.0, 0.0, 0.0, 1.0]),
    ("Area",                      [0.0, 2.0, 0.0, 0.0]),
    ("Volume",                    [0.0, 3.0, 0.0, 0.0]),
    ("Velocity",                  [0.0, 1.0, -1.0, 0.0]),
    ("Acceleration",              [0.0, 1.0, -2.0, 0.0]),
    ("Force",                     [1.0, 1.0, -2.0, 0.0]),
    ("Angular Velocity",          [0.0, 0.0, -1.0, 1.0]),
    ("Angular Acceleration",      [0.0, 0.0, -2.0, 1.0]),
    ("Angular Momentum",          [1.0, 2.0, -1.0, 0.0]),
    ("Specific Angular Momentum", [0.0, 2.0, -1.0, 0.0]),
    ("Dimensionless",             [0.0, 0.0, 0.0, 0.0]),
];

//============================================================================
// Parse table entries
//============================================================================
/// Table entries when generated
#[derive(Debug, PartialEq)]
pub struct ParsedUnit {
    /// the name as written, e.g. "kHz"
    pub symbol: &'static str,
    /// index of the named unit in [`UNITS`]
    pub unit:   usize,
    /// index of the prefix in [`PREFIXES`], if any
    pub prefix: Option<usize>,
    pub powers: [f64; 4],
    pub scales: [f64; 4],
}

/// Apply a metric prefix to the scales of a named unit.
///
/// The prefix scales the unit as a whole, so it goes on the unit's first
/// dimension only. A dimension with a negative power holds the scale of its
/// reciprocal, so there the prefix is inverted: GHz is 1/nsec, not 1/Gsec.
/// Same arithmetic as the Python `_prefixed_scales`.
pub fn prefixed_scales(factor: f64, powers: &[f64; 4], scales: &[f64; 4]) -> [f64; 4] {
    let mut prefixed = *scales;
    if let Some(i) = powers.iter().position(|&p| p != 0.0) {
        // exact reciprocal of the power of ten (1 / 1e-9 is not exactly 1e9)
        let f = if powers[i] < 0.0 { 10f64.powf(-factor.log10()) } else { factor };
        // a power-of-ten scale times the prefix in log space (1e3 * 1e-9 is
        // 1.0000000000000002e-06 in floating point, not 1e-6)
        let (ls, lf) = (prefixed[i].log10(), f.log10());
        prefixed[i] = if prefixed[i] > 0.0 && ls.fract() == 0.0 && lf.fract() == 0.0 {
            10f64.powf(ls + lf)
        } else {
            prefixed[i] * f
        };
    }
    prefixed
}