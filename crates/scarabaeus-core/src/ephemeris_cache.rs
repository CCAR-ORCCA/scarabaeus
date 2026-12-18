// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

// Chebyshev components
pub struct ChebyRecord {
    pub t_mid:    f64,
    pub t_rad:    f64,
    pub x_coeffs: Vec<f64>,
    pub y_coeffs: Vec<f64>,
    pub z_coeffs: Vec<f64>,
}

impl ChebyRecord {
    pub fn eval_pos(&self, t: f64) -> [f64; 3] {
        [clenshaw(&self.x_coeffs, self.t_mid, self.t_rad, t),
         clenshaw(&self.y_coeffs, self.t_mid, self.t_rad, t),
         clenshaw(&self.z_coeffs, self.t_mid, self.t_rad, t)]
    }

    pub fn contains(&self, t: f64) -> bool {
        t >= self.t_mid - self.t_rad && t <= self.t_mid + self.t_rad
    }
}

/// Evalate a given set of Chebyshev coefficients using the Clenshaw algorithm
pub fn clenshaw(coeffs: &[f64], t_mid: f64, t_rad: f64, t: f64) -> f64 {
    let s: f64 = (t - t_mid) / t_rad;
    let n: usize = coeffs.len();
    if n == 0 { return 0.0; }
    if n == 1 { return coeffs[0]; }

    let mut b_prev: f64 = 0.0;
    let mut b_curr: f64 = 0.0;
    for &c in coeffs[1..].iter().rev() {
        let b_next: f64 = c + 2.0 * s * b_curr - b_prev;
        b_prev = b_curr;
        b_curr = b_next;
    }
    coeffs[0] + s * b_curr - b_prev
}

//============================================================================
// Ephemeris Cache
//============================================================================
/// Chebyshev ephemeris for a set of bodies, read out of the loaded SPKs.
///
/// Positions only: the models that use them (third-body gravity, SRP) do their
/// own dynamics.
pub struct EphemerisCache {
    pub coeffs : Vec<Vec<ChebyRecord>>,
    pub ids    : Vec<i32>,
    pub centers: Vec<i32>,
}

/// methods exposed to python
impl EphemerisCache {
    /// class constructor
    pub fn new(
        body_coeffs: Vec<Vec<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)>>,
        body_ids   : Vec<i32>,
        center_ids : Vec<i32>,
    ) -> Self {
        let coeffs: Vec<Vec<ChebyRecord>> = body_coeffs.into_iter()
            .map(|records: Vec<(f64, f64, Vec<f64>, Vec<f64>, Vec<f64>)>| {
                records.into_iter()
                    .map(|(t_mid, t_rad, x, y, z)| ChebyRecord {
                        t_mid, t_rad,
                        x_coeffs: x,
                        y_coeffs: y,
                        z_coeffs: z,
                    })
                    .collect()
            })
            .collect();

        Self {coeffs : coeffs,
              ids    : body_ids,
              centers: center_ids,}
    }
}

/// rust-only methods
impl EphemerisCache {
    /// Cache index of `body_id`.
    pub fn body_index(&self, body_id: i32) -> Result<usize, String> {
        self.ids.iter().position(|&id| id == body_id)
            .ok_or_else(|| format!("body {} not in cache", body_id))
    }

    /// Get SSB-relative position of body at body_idx, resolving center chaining.
    pub fn get_pos(&self, body_idx: usize, t: f64)
        -> Result<[f64; 3], Box<dyn std::error::Error>>
    {
        let records: &Vec<ChebyRecord> = &self.coeffs[body_idx];

        let idx: usize = records
            .partition_point(|r: &ChebyRecord| r.t_mid - r.t_rad <= t)
            .saturating_sub(1);

        let raw: [f64; 3] = if idx < records.len() && records[idx].contains(t) {
            records[idx].eval_pos(t)
        } else {
            return Err(format!("no record covers epoch {}", t).into());
        };

        let center_id: i32 = self.centers[body_idx];

        if center_id == 0 {
            return Ok(raw);
        }

        match self.ids.iter().position(|&id| id == center_id) {
            Some(parent_idx) => {
                let parent: [f64; 3] = self.get_pos(parent_idx, t)?;
                Ok([
                    raw[0] + parent[0],
                    raw[1] + parent[1],
                    raw[2] + parent[2],
                ])
            }
            None => Err(format!("body {} (idx {}) has center {} but center not found in cache \
                                 - add parent body to bodies_to_cache",
                                self.ids[body_idx], body_idx, center_id).into())
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_pos_evaluates_and_chains_centers() {
        // body 5 is SSB-centred; body 599 is centred on body 5.
        // One record each, covering t in [0, 100] (t_mid = 50, t_rad = 50).
        let cache = EphemerisCache::new(
            vec![
                vec![(50.0, 50.0, vec![100.0, 10.0], vec![200.0], vec![300.0])],
                vec![(50.0, 50.0, vec![1.0], vec![2.0], vec![3.0])],
            ],
            vec![5, 599],
            vec![0, 5],
        );

        // t = 25 -> s = -0.5, so body 5 x = 100 + 10 * (-0.5) = 95
        assert_eq!(cache.get_pos(0, 25.0).unwrap(), [95.0, 200.0, 300.0]);

        // body 599 = its own offset + body 5
        assert_eq!(cache.get_pos(1, 25.0).unwrap(), [96.0, 202.0, 303.0]);
    }

    #[test]
    #[ignore = "add later"]
    fn add_more_tests() {
        assert_eq!(0.0, 0.0);
    }
}

