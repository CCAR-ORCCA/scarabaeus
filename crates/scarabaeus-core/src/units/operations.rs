// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Unit math operations.
//!
//! Scales that are exact powers of ten are combined in log space, because
//! `1e-3 * 1e9` is not exactly `1e6`. Every other scale uses 
//! floating-point.

use super::{Unit, UnitsError};

//============================================================================
// Exact scale arithmetic
//============================================================================
/// `log10(x)` when `x` is an exact power of ten, else `None`.
#[inline]
fn power_of_ten(x: f64) -> Option<f64> {
    if x > 0.0 {
        let l = x.log10();
        if l.fract() == 0.0 {
            return Some(l);
        }
    }
    None
}

/// Product of two scale factors, exact when both are powers of ten.
///
/// Powers of ten are added in log space: 1e-3 * 1e9 is not exactly 1e6 in
/// floating point, and equality of units compares scales exactly.
pub fn exact_product(a: f64, b: f64) -> f64 {
    if a == 1.0 {
        return b;
    }
    if b == 1.0 {
        return a;
    }
    if let (Some(la), Some(lb)) = (power_of_ten(a), power_of_ten(b)) {
        return 10f64.powf(la + lb);
    }
    a * b
}

/// Reciprocal of a scale factor, exact when it is a power of ten.
pub fn exact_reciprocal(a: f64) -> f64 {
    if let Some(la) = power_of_ten(a) {
        return 10f64.powf(-la);
    }
    1.0 / a
}

/// Quotient of two scale factors, exact when both are powers of ten.
///
/// Gives the same result as `exact_product(a, exact_reciprocal(b))` whenever
/// one of them is 1 or both are powers of ten; otherwise it divides once
/// instead of multiplying by a rounded reciprocal, so `a / a` is exactly 1.
pub fn exact_quotient(a: f64, b: f64) -> f64 {
    if b == 1.0 {
        return a;
    }
    if a == 1.0 {
        return exact_reciprocal(b);
    }
    if let (Some(la), Some(lb)) = (power_of_ten(a), power_of_ten(b)) {
        return 10f64.powf(la - lb);
    }
    // two scales a prefix apart (arcsec and darcsec) are not powers of ten,
    // but their ratio is: take it from the difference of the logs, as the
    // Python ArrayWUnits.convert_to did (`a / b` is 9.999999999999998 there)
    if a > 0.0 && b > 0.0 {
        let l = a.log10() - b.log10();
        if l.fract() == 0.0 {
            return 10f64.powf(l);
        }
    }
    a / b
}

/// Size in base units of one dimension of a unit (1 when it is unused).
#[inline]
pub fn dimension_size(scale: f64, power: f64) -> f64 {
    if power == 0.0 || scale == 0.0 {
        return 1.0;
    }
    if power > 0.0 { scale } else { exact_reciprocal(scale) }
}

/// A scale as a size, with an unused (zero) scale counting as 1.
#[inline]
fn magnitude(scale: f64) -> f64 {
    if scale == 0.0 { 1.0 } else { scale }
}

/// `scale ** e` for one dimension, exact when the scale is a power of ten.
#[inline]
fn scale_pow(scale: f64, e: f64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    if let Some(k) = power_of_ten(scale) {
        return 10f64.powf(k * e);
    }
    scale.powf(e)
}

//============================================================================
// Unit operations
//============================================================================
impl Unit {
    /// Product (`sign` = 1) or quotient (`sign` = -1) of two units.
    ///
    /// The size of a unit in base units is the product, over its dimensions,
    /// of each scale raised to the sign of that dimension's power: a scale
    /// already holds the power (km^2 has the scale 1e6) and a negative power
    /// holds the scale of the reciprocal (1/msec has the scale 1e-3). Sizes
    /// multiply, so the size of each dimension of the result is the product
    /// of the sizes of that dimension in the operands.
    ///
    /// A dimension whose powers cancel leaves its size behind (the 1e6 of the
    /// Mg in kN divided by the 1e-3 of 1/kg). That leftover factor goes on the
    /// first dimension the result keeps, the same place a metric prefix goes,
    /// so kN/kg is km/sec^2. When no dimension is left there is nowhere to put
    /// it, and it is returned instead: kHz*sec is unitless with a factor 1000.
    ///
    /// A dimension that neither operand gives a scale (a scale of 0) keeps a
    /// scale of 0 unless the leftover factor lands on it.
    ///
    /// Returns the resulting unit and the factor the values must be multiplied
    /// by to express the product in that unit. The factor is 1 unless the
    /// result is unitless.
    pub fn combine(&self, other: &Unit, sign: f64) -> (Unit, f64) {
        let mut new_pwr = [0.0_f64; 4];
        let mut other_pwr = [0.0_f64; 4];
        for i in 0..4 {
            other_pwr[i] = sign * other.powers[i];
            new_pwr[i] = self.powers[i] + other_pwr[i];
        }

        let mut sizes: Vec<(usize, f64)> = Vec::with_capacity(4);
        let mut leftover = 1.0_f64;
        for i in 0..4 {
            let (sp, op) = (self.powers[i], other_pwr[i]);
            if sp == 0.0 && op == 0.0 {
                continue;
            }
            if new_pwr[i] == 0.0 {
                // cancelled: one power is positive and the other negative, so
                // the size is the positive side's scale over the negative's
                let (num, den) = if sp > 0.0 {
                    (magnitude(self.scales[i]), magnitude(other.scales[i]))
                } else {
                    (magnitude(other.scales[i]), magnitude(self.scales[i]))
                };
                leftover = exact_product(leftover, exact_quotient(num, den));
            } else {
                let size = exact_product(
                    dimension_size(self.scales[i], sp),
                    dimension_size(other.scales[i], op),
                );
                sizes.push((i, size));
            }
        }

        if sizes.is_empty() {
            return (Unit::new(new_pwr, [0.0; 4]), leftover);
        }

        sizes[0].1 = exact_product(sizes[0].1, leftover);

        let mut new_scl = [0.0_f64; 4];
        for (i, size) in sizes {
            let scaleless = self.scales[i] == 0.0 && other.scales[i] == 0.0;
            if scaleless && size == 1.0 {
                continue;
            }
            new_scl[i] = if new_pwr[i] > 0.0 { size } else { exact_reciprocal(size) };
        }
        (Unit::new(new_pwr, new_scl), 1.0)
    }

    /// `self * other`, refusing a unitless result whose factor is not 1.
    pub fn mul(&self, other: &Unit) -> Result<Unit, UnitsError> {
        let (unit, factor) = self.combine(other, 1.0);
        if factor != 1.0 {
            return Err(UnitsError::UnitlessProduct {
                lhs: self.name(), op: '*', rhs: other.name(), factor,
            });
        }
        Ok(unit)
    }

    /// `self / other`, refusing a unitless result whose factor is not 1.
    pub fn div(&self, other: &Unit) -> Result<Unit, UnitsError> {
        let (unit, factor) = self.combine(other, -1.0);
        if factor != 1.0 {
            return Err(UnitsError::UnitlessProduct {
                lhs: self.name(), op: '/', rhs: other.name(), factor,
            });
        }
        Ok(unit)
    }

    /// The unit multiplied by a plain number, which becomes part of its size.
    ///
    /// The number scales the unit as a whole, so it goes on the first
    /// dimension the unit uses, the same place a metric prefix and the
    /// leftover of a cancelled dimension go: 1000 times msec is sec. A
    /// dimension with a negative power holds the scale of its reciprocal, so
    /// there the size is stored inverted: 1000 / msec is 1/microsec.
    ///
    /// Fails if the unit is unitless and the number is not 1: there is no
    /// dimension to hold it.
    pub fn times_number(&self, number: f64) -> Result<Unit, UnitsError> {
        let mut scales = self.scales;
        if number == 1.0 {
            return Ok(Unit::new(self.powers, scales));
        }
        let Some(i) = self.powers.iter().position(|&p| p != 0.0) else {
            return Err(UnitsError::UnitlessTimesNumber { unit: self.name(), number });
        };
        let size = exact_product(dimension_size(scales[i], self.powers[i]), number);
        scales[i] = if self.powers[i] > 0.0 { size } else { exact_reciprocal(size) };
        Ok(Unit::new(self.powers, scales))
    }

    /// The unit raised to a power. Powers multiply by `e`; each used scale is
    /// raised to `|e|` (a negative power already holds the reciprocal).
    pub fn pow(&self, e: f64) -> Unit {
        let a = e.abs();
        let mut powers = [0.0_f64; 4];
        let mut scales = [0.0_f64; 4];
        for i in 0..4 {
            powers[i] = self.powers[i] * e;
            scales[i] = scale_pow(self.scales[i], a);
        }
        Unit::new(powers, scales)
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
    fn exact_helpers() {
        assert_eq!(exact_product(1e-3, 1e9), 1e6);
        assert_eq!(exact_product(1.0, 60.0), 60.0);
        assert_eq!(exact_reciprocal(1e-9), 1e9);
        assert_eq!(exact_reciprocal(60.0), 1.0 / 60.0);
        assert_eq!(exact_quotient(1e3, 1e-3), 1e6);
        assert_eq!(exact_quotient(149597870700.0, 149597870700.0), 1.0);
        assert_eq!(dimension_size(0.0, 1.0), 1.0);
        assert_eq!(dimension_size(1e3, -1.0), 1e-3);
    }

    #[test]
    fn products_and_quotients() {
        let km_per_sec = u("km").div(&u("sec")).unwrap();
        assert_eq!(km_per_sec.powers(), [0.0, 1.0, -1.0, 0.0]);
        assert_eq!(km_per_sec.scales(), [0.0, 1e3, 1.0, 0.0]);
        // kN / kg = km / sec^2: the leftover Mg / kg lands on length
        let acc = u("kN").div(&u("kg")).unwrap();
        assert_eq!(acc.scales(), [0.0, 1e3, 1.0, 0.0]);
        assert_eq!(acc.powers(), [0.0, 1.0, -2.0, 0.0]);
    }

    #[test]
    fn cancelled_dimensions_return_a_factor() {
        let (r, f) = u("km").combine(&u("m"), -1.0);
        assert!(r.is_unitless());
        assert_eq!(f, 1e3);
        let (r, f) = u("kHz").combine(&u("sec"), 1.0);
        assert!(r.is_unitless());
        assert_eq!(f, 1e3);
        assert!(matches!(u("kHz").mul(&u("sec")), Err(UnitsError::UnitlessProduct { .. })));
    }

    #[test]
    fn a_unit_over_itself_is_exactly_unitless() {
        // bug U11: these used to leave 0.9999999999999999
        for name in ["AU", "LD", "lsec", "min", "deg", "arcmin", "kN"] {
            let a = u(name);
            assert_eq!(a.combine(&a, -1.0), (Unit::UNITLESS, 1.0), "{name}");
        }
        let root_km = u("km").pow(0.5);
        assert_eq!(root_km.div(&root_km).unwrap(), Unit::UNITLESS);
    }

    #[test]
    fn numbers_scale_the_first_dimension() {
        assert_eq!(u("km").times_number(1000.0).unwrap().scales(), [0.0, 1e6, 0.0, 0.0]);
        assert_eq!(u("msec").times_number(1000.0).unwrap(), u("sec"));
        // 1000 / msec is 1 / microsec
        let per_msec = u("msec").pow(-1.0);
        assert_eq!(per_msec.times_number(1000.0).unwrap(), u("microsec").pow(-1.0));
        assert_eq!(u("km").times_number(1.0).unwrap(), u("km"));
        assert!(matches!(
            Unit::UNITLESS.times_number(2.0),
            Err(UnitsError::UnitlessTimesNumber { .. })
        ));
        assert_eq!(Unit::UNITLESS.times_number(1.0).unwrap(), Unit::UNITLESS);
    }

    #[test]
    fn powers() {
        assert_eq!(u("km").pow(2.0).scales(), [0.0, 1e6, 0.0, 0.0]);
        assert_eq!(u("km").pow(-1.0).powers(), [0.0, -1.0, 0.0, 0.0]);
        assert_eq!(u("km").pow(-1.0).scales(), [0.0, 1e3, 0.0, 0.0]);
        assert_eq!(u("km").pow(0.0), Unit::UNITLESS);
        // powers of ten are exact (bug U10, for power-of-ten scales)
        assert_eq!(u("mm").pow(1.0 / 3.0).scales(), [0.0, 0.1, 0.0, 0.0]);
        assert_eq!(u("mm").pow(1.0 / 3.0).pow(3.0), u("mm"));
        assert_eq!(u("km").pow(0.5).pow(2.0), u("km"));
        // other scales use powf
        let deg = std::f64::consts::PI / 180.0;
        assert_eq!(u("deg").pow(2.0).scales(), [0.0, 0.0, 0.0, deg.powf(2.0)]);
    }

    #[test]
    fn prefix_ratios_are_exact() {
        // scales a prefix apart: neither is a power of ten, their ratio is
        assert_eq!(u("arcsec").combine(&u("darcsec"), -1.0).1, 10.0);
        assert_eq!(u("Tarcsec").combine(&u("picoarcsec"), -1.0).1, 1e24);
        // a power-of-ten scale times a prefix is exact (1e3 * 1e-9 is not 1e-6)
        assert_eq!(u("nN").scales(), [1e-6, 1.0, 1.0, 0.0]);
        assert_eq!(u("nN").combine(&u("mN"), -1.0).1, 1e-6);
    }
}