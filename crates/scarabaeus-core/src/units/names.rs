// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Names of units and dimensions.

use super::table::{
    prefixed_scales, BASE_DIMENSION_NAMES, BASE_UNIT_SYMBOLS, NAMED_DIMENSIONS, PREFIXES, UNITS,
};
use super::{Unit, PARSE_ORDER, PARSE_TABLE};

/// Index of the first named unit that is not a base unit (`lsec`); the
/// entries before it are g, m, sec, rad and unitless.
const FIRST_NAMED: usize = 5;

/// Tolerance for recognising a per-dimension scale as a prefix or a named
/// unit. Names are for display only; equality of units stays exact.
const NAME_REL_TOL: f64 = 1e-12;

//============================================================================
// Number formatting
//============================================================================
/// A number as Python prints it in names: integers without a decimal point,
/// others in shortest round-trip form.
pub fn fmt_num(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// Python's `format(x, '.2E')`, e.g. `2.00E+03`.
pub fn fmt_e2(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "NAN".into() } else if x > 0.0 { "INF".into() } else { "-INF".into() };
    }
    let s = format!("{x:.2e}");
    let (mantissa, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    format!("{mantissa}E{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
}

/// Python's `format(x, 'g')`: 6 significant digits, trailing zeros dropped,
/// scientific notation outside 1e-4 <= |x| < 1e6.
pub fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    // the exponent after rounding to 6 significant digits
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..6).contains(&exp) {
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let fixed = format!("{x:.*}", (5 - exp) as usize);
        if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            fixed
        }
    }
}

//============================================================================
// Dimension names
//============================================================================
/// The name of a set of dimensional powers: its common name if it has one
/// (`Area`, `Force`, ...), otherwise its power relation in words
/// (`Mass times Length per Square Time`).
pub fn dimension_name(powers: &[f64; 4]) -> String {
    if let Some((name, _)) = NAMED_DIMENSIONS.iter().find(|(_, p)| p == powers) {
        return (*name).to_string();
    }

    let mut positive: Vec<String> = Vec::new();
    let mut negative: Vec<String> = Vec::new();
    for (i, &p) in powers.iter().enumerate() {
        if p == 0.0 {
            continue;
        }
        let base = BASE_DIMENSION_NAMES[i];
        let a = p.abs();
        let order = if a == 1.0 {
            base.to_string()
        } else if a == 2.0 {
            format!("Square {base}")
        } else if a == 3.0 {
            format!("Cubic {base}")
        } else if a.fract() == 0.0 {
            format!("{base} to the {}th", fmt_num(a))
        } else {
            // fractional powers: "Length to the 0.5" (bug D3: was "0.5th")
            format!("{base} to the {}", fmt_num(a))
        };
        if p > 0.0 { positive.push(order) } else { negative.push(format!("per {order}")) }
    }

    let n = positive.len();
    let mut parts: Vec<String> = positive
        .into_iter()
        .enumerate()
        .map(|(i, d)| if i + 1 < n { format!("{d} times") } else { d })
        .collect();
    parts.extend(negative);
    parts.join(" ")
}

//============================================================================
// Unit names
//============================================================================
/// Relative closeness, for recognising scales in names only.
#[inline]
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= NAME_REL_TOL * a.abs().max(b.abs())
}

/// The symbol for dimension `i` of a unit with the given power and scale, and
/// whether it is plain (a base unit with no prefix). `None` when the scale is
/// neither a metric prefix nor a named unit.
fn dimension_symbol(i: usize, power: f64, scale: f64) -> Option<(String, bool)> {
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    let base = BASE_UNIT_SYMBOLS[i];
    let a = power.abs();

    // a metric prefix on the base unit: the scale is 10^(k |power|)
    let k = scale.log10() / a;
    let k_round = k.round();
    if (k - k_round).abs() < 1e-9 {
        if k_round == 0.0 {
            return Some((base.to_string(), true));
        }
        if let Some(p) = PREFIXES.iter().find(|p| p.factor.log10().round() == k_round) {
            return Some((format!("{}{}", p.symbol, base), false));
        }
    }

    // a single-dimension named unit with a positive power (AU, min, deg, ...),
    // with or without a prefix
    let per_unit = if a == 1.0 { scale } else { scale.powf(1.0 / a) };
    for def in &UNITS[FIRST_NAMED..] {
        if def.powers.iter().filter(|&&p| p != 0.0).count() != 1 || def.powers[i] <= 0.0 {
            continue;
        }
        if near(def.scales[i], per_unit) {
            return Some((def.symbol.to_string(), false));
        }
        if def.prefixable {
            for p in &PREFIXES {
                if near(prefixed_scales(p.factor, &def.powers, &def.scales)[i], per_unit) {
                    return Some((format!("{}{}", p.symbol, def.symbol), false));
                }
            }
        }
    }
    None
}

/// The compound name of a unit, built per dimension, and whether every part of
/// it is plain. `None` when some dimension has no symbol.
fn compound_name(powers: &[f64; 4], scales: &[f64; 4]) -> Option<(String, bool)> {
    let mut numerator: Vec<(String, f64)> = Vec::new();
    let mut denominator: Vec<(String, f64)> = Vec::new();
    let mut plain = true;
    for i in 0..4 {
        let p = powers[i];
        if p == 0.0 {
            continue;
        }
        let (symbol, is_plain) = dimension_symbol(i, p, scales[i])?;
        plain &= is_plain;
        if p > 0.0 { numerator.push((symbol, p)) } else { denominator.push((symbol, p.abs())) }
    }

    let term = |(s, a): &(String, f64)| {
        if *a == 1.0 { s.clone() } else { format!("{s}^{}", fmt_num(*a)) }
    };
    let name = match (numerator.is_empty(), denominator.is_empty()) {
        (false, true) => numerator.iter().map(term).collect::<Vec<_>>().join("*"),
        (true, false) => denominator
            .iter()
            .map(|(s, a)| format!("{s}^-{}", fmt_num(*a)))
            .collect::<Vec<_>>()
            .join("*"),
        _ => {
            let num = numerator.iter().map(term).collect::<Vec<_>>().join("*");
            let den = denominator.iter().map(term).collect::<Vec<_>>().join("*");
            let num = if numerator.len() > 1 { format!("({num})") } else { num };
            let den = if denominator.len() > 1 { format!("({den})") } else { den };
            format!("{num}/{den}")
        }
    };
    Some((name, plain))
}

/// The bracketed description used when no symbol fits, as in Python:
/// `[(2.00E+03 m^1)]`.
fn fallback_name(powers: &[f64; 4], scales: &[f64; 4]) -> String {
    let parts: Vec<String> = (0..4)
        .filter(|&i| powers[i] != 0.0)
        .map(|i| format!("({} {}^{})", fmt_e2(scales[i]), BASE_UNIT_SYMBOLS[i], fmt_num(powers[i])))
        .collect();
    format!("[{}]", parts.join(" "))
}

/// The written name of a unit.
pub fn unit_name(unit: &Unit) -> String {
    if unit.is_unitless() {
        return "unitless".to_string();
    }
    let (powers, scales) = (unit.powers(), unit.scales());

    // named units, exactly
    for def in &UNITS[FIRST_NAMED..] {
        if def.powers == powers && def.scales == scales {
            return def.symbol.to_string();
        }
    }

    // prefixed single-dimension named units (kHz, marcsec)
    for def in &UNITS[FIRST_NAMED..] {
        if def.prefixable && def.powers.iter().filter(|&&p| p != 0.0).count() == 1 && def.powers == powers {
            for p in &PREFIXES {
                if prefixed_scales(p.factor, &def.powers, &def.scales) == scales {
                    return format!("{}{}", p.symbol, def.symbol);
                }
            }
        }
    }

    let compound = compound_name(&powers, &scales);

    // prefixed table entries (kN, kmu), unless the compound name is plain
    let plain = matches!(compound, Some((_, true)));
    if !plain {
        for name in PARSE_ORDER {
            let entry = PARSE_TABLE.get(name).unwrap();
            if entry.prefix.is_some() && entry.powers == powers && entry.scales == scales {
                return entry.symbol.to_string();
            }
        }
    }

    match compound {
        Some((name, _)) => name,
        None => fallback_name(&powers, &scales),
    }
}

//============================================================================
// Tests
//============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    fn u(name: &str) -> Unit {
        Unit::parse(name).unwrap()
    }

    #[test]
    fn number_formats() {
        assert_eq!(fmt_num(2.0), "2");
        assert_eq!(fmt_num(-3.0), "-3");
        assert_eq!(fmt_num(0.5), "0.5");
        assert_eq!(fmt_num(1.0 / 3.0), "0.3333333333333333");
        assert_eq!(fmt_e2(2000.0), "2.00E+03");
        assert_eq!(fmt_e2(std::f64::consts::PI / 180.0), "1.75E-02");
        assert_eq!(fmt_g(1000.0), "1000");
        assert_eq!(fmt_g(1e6), "1e+06");
        assert_eq!(fmt_g(1e-3), "0.001");
        assert_eq!(fmt_g(1e-5), "1e-05");
        assert_eq!(fmt_g(3.7), "3.7");
        assert_eq!(fmt_g(0.9999999999999999), "1");
        assert_eq!(fmt_g(123456789.0), "1.23457e+08");
        assert_eq!(fmt_g(-2.5), "-2.5");
    }

    #[test]
    fn dimension_names() {
        assert_eq!(dimension_name(&[0.0, 0.0, 1.0, 0.0]), "Time");
        assert_eq!(dimension_name(&[0.0, 0.0, 0.0, 0.0]), "Dimensionless");
        assert_eq!(dimension_name(&[0.0, 1.0, -2.0, 0.0]), "Acceleration");
        assert_eq!(dimension_name(&[0.0, -1.0, 0.0, 0.0]), "per Length");
        assert_eq!(dimension_name(&[0.0, 4.0, 0.0, 0.0]), "Length to the 4th");
        assert_eq!(dimension_name(&[0.0, 0.5, 0.0, 0.0]), "Length to the 0.5");
        assert_eq!(
            dimension_name(&[1.0, 1.0, -2.0, -1.0]),
            "Mass times Length per Square Time per Angle"
        );
        assert_eq!(dimension_name(&[3.0, 0.0, -2.0, 1.0]), "Cubic Mass times Angle per Square Time");
    }

    #[test]
    fn named_and_prefixed_units() {
        for name in ["km", "kg", "g", "sec", "msec", "Hz", "kHz", "GHz", "N", "mu", "AU", "deg",
                     "marcsec", "min", "day", "kN", "kmu", "GN", "TN"] {
            assert_eq!(u(name).name(), name);
        }
        assert_eq!(Unit::UNITLESS.name(), "unitless");
        assert_eq!(u("pix").name(), "unitless");
    }

    #[test]
    fn plain_compound_beats_a_prefixed_table_entry() {
        assert_eq!(u("nmu").name(), "m^3/sec^2");
        assert_eq!(u("mN").name(), "(g*m)/sec^2");
    }

    #[test]
    fn compound_names() {
        let km = u("km");
        let sec = u("sec");
        assert_eq!(km.div(&sec).unwrap().name(), "km/sec");
        assert_eq!(km.div(&sec.pow(2.0)).unwrap().name(), "km/sec^2");
        assert_eq!(u("kg").mul(&km).unwrap().name(), "kg*km");
        assert_eq!(km.pow(0.5).name(), "km^0.5");
        // denominator only (bug U5: these fell back to brackets)
        assert_eq!(km.pow(-1.0).name(), "km^-1");
        assert_eq!(sec.pow(-2.0).name(), "sec^-2");
        // named units inside compound names (bug U5)
        assert_eq!(km.mul(&u("deg")).unwrap().name(), "km*deg");
        assert_eq!(u("AU").pow(2.0).name(), "AU^2");
        assert_eq!(u("min").pow(-1.0).name(), "min^-1");
        // a derived unit equal to a prefixed table entry takes its name
        let tg_m = u("Tg").mul(&u("m")).unwrap();
        assert_eq!(tg_m.div(&sec.pow(2.0)).unwrap().name(), "GN");
        // nothing fits: bracketed description
        assert_eq!(km.times_number(2.0).unwrap().name(), "[(2.00E+03 m^1)]");
    }
}